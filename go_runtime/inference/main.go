package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"time"
)

// Node represents a decision or leaf node in an exported XGBoost tree.
// Cover and ExpectedValue V(v) = (C_L*V(L) + C_R*V(R))/(C_L + C_R) are precomputed bottom-up.
type Node struct {
	ID            int       `json:"id"`
	Feature       int       `json:"feature"`
	Threshold     float64   `json:"threshold"`
	Left          int       `json:"left"`
	Right         int       `json:"right"`
	Value         []float64 `json:"value"`
	Cover         float64   `json:"cover,omitempty"`
	ExpectedValue float64   `json:"expected_value"`
	leftIdx       int
	rightIdx      int
}

type Tree struct {
	ID       int    `json:"id"`
	Class    int    `json:"class"`
	Nodes    []Node `json:"nodes"`
	rootIdx  int
	rootExpV float64
}

type Model struct {
	Format        string    `json:"format"`
	Version       string    `json:"version"`
	ModelType     string    `json:"model_type"`
	NumClasses    int       `json:"num_classes"`
	NativeFloat32 bool      `json:"native_float32,omitempty"`
	BaseScore     []float64 `json:"base_score"`
	FeatureNames  []string  `json:"feature_names"`
	Trees         []Tree    `json:"trees"`
}

type FeatureAttribution struct {
	Feature string  `json:"feature"`
	Value   float64 `json:"value"`
	Delta   float64 `json:"delta"`
	Share   float64 `json:"share"`
	MITRE   string  `json:"mitre"`
}

type ExplanationResult struct {
	Label                     string               `json:"label"`
	PredClass                 int                  `json:"pred_class"`
	ContrastBaseClass         int                  `json:"contrast_base_class"`
	Confidence                float64              `json:"confidence"`
	Probabilities             map[string]float64   `json:"probabilities"`
	TopReasons                []FeatureAttribution `json:"top_reasons"`
	AllContrastDeltas         []float64            `json:"all_contrast_deltas,omitempty"`
	ContrastCompletenessError float64              `json:"contrast_completeness_error"`
	CompletenessError         float64              `json:"completeness_error"`
	LatencyMicros             int64                `json:"latency_us"`
	LatencyNanos              int64                `json:"latency_ns"`
}

var mitreMap = map[string]string{
	"is_lolbin":                  "T1218 (Signed Binary Proxy Execution)",
	"is_parent_lolbin":           "T1059 (Command & Scripting Interpreter)",
	"office_spawns_lolbin":       "T1204.002 (Malicious File / User Execution)",
	"cmdline_has_base64_pattern": "T1027 (Obfuscated Files or Information)",
	"cmdline_entropy":            "T1027 (Obfuscated / Encoded Command)",
	"suspicious_token_hits":      "T1059.001 (PowerShell / Suspicious Flags)",
	"suspicious_path_hit":        "T1036 (Masquerading / User-Writable Path)",
	"script_block_entropy":       "T1059.001 (Obfuscated PowerShell Script)",
	"persistence_reg_hit":        "T1547.001 (Registry Run Keys Persistence)",
	"target_is_lsass":            "T1003.001 (OS Credential Dumping: LSASS)",
	"is_uncommon_port":           "T1571 (Non-Standard Port C2)",
	"dns_entropy":                "T1071.004 (DNS Tunneling / DGA)",
}

var classLabels = []string{"BENIGN", "SUSPICIOUS", "MALICIOUS"}

func LoadModel(path string) (*Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m Model
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, err
	}
	if m.NumClasses != 3 || len(m.FeatureNames) != 21 || len(m.BaseScore) != 3 || len(m.Trees) == 0 {
		return nil, fmt.Errorf("expected 3 classes, 21 features, 3 intercepts and nonempty trees")
	}
	for i := range m.Trees {
		t := &m.Trees[i]
		idToIdx := make(map[int]int, len(t.Nodes))
		for j := range t.Nodes {
			idToIdx[t.Nodes[j].ID] = j
		}
		t.rootIdx = idToIdx[0]
		for j := range t.Nodes {
			n := &t.Nodes[j]
			if n.Left != -1 {
				if idx, ok := idToIdx[n.Left]; ok {
					n.leftIdx = idx
				} else {
					n.leftIdx = -1
				}
			} else {
				n.leftIdx = -1
			}
			if n.Right != -1 {
				if idx, ok := idToIdx[n.Right]; ok {
					n.rightIdx = idx
				} else {
					n.rightIdx = -1
				}
			} else {
				n.rightIdx = -1
			}
		}
		if len(t.Nodes) > 0 {
			computeCoverWeightedExpectedValue(t, t.rootIdx)
			t.rootExpV = t.Nodes[t.rootIdx].ExpectedValue
		}
	}
	return &m, nil
}

// Equation (1): Bottom-up Cover-Weighted Expected Value V(v) = (C_L*V(L) + C_R*V(R)) / (C_L + C_R)
func computeCoverWeightedExpectedValue(t *Tree, idx int) (float64, float64) {
	n := &t.Nodes[idx]
	cov := n.Cover
	if cov <= 0 {
		cov = 1.0
	}
	if n.leftIdx == -1 && n.rightIdx == -1 {
		if len(n.Value) > t.Class {
			n.ExpectedValue = n.Value[t.Class]
		} else if len(n.Value) > 0 {
			n.ExpectedValue = n.Value[0]
		}
		return n.ExpectedValue, cov
	}
	var leftVal, rightVal, leftCov, rightCov float64
	if n.leftIdx != -1 {
		leftVal, leftCov = computeCoverWeightedExpectedValue(t, n.leftIdx)
	}
	if n.rightIdx != -1 {
		rightVal, rightCov = computeCoverWeightedExpectedValue(t, n.rightIdx)
	}
	// If ExpectedValue was not pre-populated in JSON, compute it via empirical cover
	if n.ExpectedValue == 0 {
		if denom := leftCov + rightCov; denom > 0 {
			n.ExpectedValue = (leftCov*leftVal + rightCov*rightVal) / denom
		} else {
			n.ExpectedValue = 0.5 * (leftVal + rightVal)
		}
	}
	return n.ExpectedValue, cov
}

func softmax(logits []float64) []float64 {
	maxVal := logits[0]
	for _, v := range logits[1:] {
		if v > maxVal {
			maxVal = v
		}
	}
	probs := make([]float64, len(logits))
	var sum float64
	for i, v := range logits {
		probs[i] = math.Exp(v - maxVal)
		sum += probs[i]
	}
	for i := range probs {
		probs[i] /= sum
	}
	return probs
}

func (m *Model) Explain(features []float64, topK int, includeAllDeltas bool) ExplanationResult {
	start := time.Now()

	numClasses := m.NumClasses
	numFeatures := len(m.FeatureNames)

	rawLogits := make([]float64, numClasses)
	copy(rawLogits, m.BaseScore)
	rootSum := make([]float64, numClasses)
	copy(rootSum, m.BaseScore)
	classAttr := make([][]float64, numClasses)
	for c := 0; c < numClasses; c++ {
		classAttr[c] = make([]float64, numFeatures)
	}

	// Equation (2): Single-pass O(T * D) tree-path attribution using direct slice indices
	for i := range m.Trees {
		t := &m.Trees[i]
		c := t.Class
		rootSum[c] += t.rootExpV
		currIdx := t.rootIdx
		for currIdx != -1 {
			curr := &t.Nodes[currIdx]
			if curr.leftIdx == -1 && curr.rightIdx == -1 {
				if len(curr.Value) > c {
					rawLogits[c] += curr.Value[c]
				} else if len(curr.Value) > 0 {
					rawLogits[c] += curr.Value[0]
				}
				break
			}
			nextIdx := curr.rightIdx
			value := features[curr.Feature]
			if m.NativeFloat32 {
				value = float64(float32(value))
			}
			if value < curr.Threshold {
				nextIdx = curr.leftIdx
			}
			if nextIdx == -1 {
				break
			}
			nextNode := &t.Nodes[nextIdx]
			classAttr[c][curr.Feature] += nextNode.ExpectedValue - curr.ExpectedValue
			currIdx = nextIdx
		}
	}

	// Verify Completeness Axiom: sum_f phi_f^(c)(x) + sum_{t in T_c} V(root_t) == rawLogit_c(x)
	maxCompErr := 0.0
	for c := 0; c < numClasses; c++ {
		var attrSum float64
		for f := 0; f < numFeatures; f++ {
			attrSum += classAttr[c][f]
		}
		err := math.Abs((attrSum + rootSum[c]) - rawLogits[c])
		if err > maxCompErr {
			maxCompErr = err
		}
	}

	probs := softmax(rawLogits)

	predClass := 0
	for c := 1; c < numClasses; c++ {
		if probs[c] > probs[predClass] {
			predClass = c
		}
	}

	// Equation (3): Contrastive Delta against BENIGN (0) for alerts (c_hat in {1,2}), or vs MALICIOUS (2) if c_hat == 0
	contrastBase := 0
	if predClass == 0 && numClasses > 2 {
		contrastBase = 2
	}

	reasons := make([]FeatureAttribution, 0, numFeatures)
	var allDeltas []float64
	if includeAllDeltas {
		allDeltas = make([]float64, numFeatures)
	}
	var posSum, contrastSum float64
	for f := 0; f < numFeatures; f++ {
		delta := classAttr[predClass][f] - classAttr[contrastBase][f]
		contrastSum += delta
		if includeAllDeltas {
			allDeltas[f] = delta
		}
		if delta > 0 {
			posSum += delta
		}
		// Equation (4): Clean MITRE mapping condition: predClass != 0 && features[f] > 0
		mitreTag := ""
		if predClass != 0 && features[f] > 0 && delta > 0 {
			mitreTag = mitreMap[m.FeatureNames[f]]
		}
		reasons = append(reasons, FeatureAttribution{
			Feature: m.FeatureNames[f],
			Value:   features[f],
			Delta:   delta,
			MITRE:   mitreTag,
		})
	}

	sort.Slice(reasons, func(i, j int) bool {
		return reasons[i].Delta > reasons[j].Delta
	})

	if topK > len(reasons) {
		topK = len(reasons)
	}
	topReasons := reasons[:topK]
	if posSum > 0 {
		for i := range topReasons {
			if topReasons[i].Delta > 0 {
				topReasons[i].Share = topReasons[i].Delta / posSum
			}
		}
	}

	probMap := make(map[string]float64, numClasses)
	for c := 0; c < numClasses; c++ {
		label := fmt.Sprintf("CLASS_%d", c)
		if c < len(classLabels) {
			label = classLabels[c]
		}
		probMap[label] = probs[c]
	}

	predLabel := classLabels[predClass]
	elapsed := time.Since(start)

	return ExplanationResult{
		Label:                     predLabel,
		PredClass:                 predClass,
		ContrastBaseClass:         contrastBase,
		Confidence:                probs[predClass],
		Probabilities:             probMap,
		TopReasons:                topReasons,
		AllContrastDeltas:         allDeltas,
		ContrastCompletenessError: math.Abs(contrastSum - ((rawLogits[predClass] - rawLogits[contrastBase]) - (rootSum[predClass] - rootSum[contrastBase]))),
		CompletenessError:         maxCompErr,
		LatencyMicros:             elapsed.Microseconds(),
		LatencyNanos:              elapsed.Nanoseconds(),
	}
}

type BatchInput struct {
	Samples [][]float64 `json:"samples"`
}

type BatchOutput struct {
	ModelVersion      string              `json:"model_version"`
	NumSamples        int                 `json:"num_samples"`
	TotalMicros       int64               `json:"total_us"`
	AvgMicrosPerEvent float64             `json:"avg_us_per_event"`
	StdMicrosPerEvent float64             `json:"std_us_per_event"`
	P50Micros         float64             `json:"p50_us"`
	P95Micros         float64             `json:"p95_us"`
	P99Micros         float64             `json:"p99_us"`
	ThroughputPerSec  float64             `json:"throughput_events_per_sec"`
	MaxCompleteness   float64             `json:"max_completeness_error"`
	Results           []ExplanationResult `json:"results"`
}

func main() {
	modelPath := flag.String("model", "models/xgb_v1_soft_kd.json", "Path to cover-enriched XGBoost JSON artifact")
	benchIn := flag.String("bench-in", "", "Optional JSON file containing {\"samples\": [[21 floats], ...]} for batch XAI benchmark")
	benchOut := flag.String("bench-out", "", "Optional output JSON path for batch XAI benchmark")
	repeat := flag.Int("repeat", 20, "Number of timing passes over batch samples for accurate microsecond measurement")
	flag.Parse()

	model, err := LoadModel(*modelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to load model: %v\n", err)
		os.Exit(1)
	}

	if *benchIn != "" {
		raw, err := os.ReadFile(*benchIn)
		if err != nil {
			fmt.Fprintf(os.Stderr, "failed to read bench-in: %v\n", err)
			os.Exit(1)
		}
		var bi BatchInput
		if err := json.Unmarshal(raw, &bi); err != nil {
			fmt.Fprintf(os.Stderr, "failed to parse bench-in: %v\n", err)
			os.Exit(1)
		}
		n := len(bi.Samples)
		if n == 0 || *repeat < 1 {
			fmt.Fprintln(os.Stderr, "empty samples or nonpositive repeat")
			os.Exit(2)
		}
		for _, sample := range bi.Samples {
			if len(sample) != len(model.FeatureNames) {
				fmt.Fprintln(os.Stderr, "feature count mismatch")
				os.Exit(2)
			}
			for _, v := range sample {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					fmt.Fprintln(os.Stderr, "nonfinite feature")
					os.Exit(2)
				}
			}
		}
		results := make([]ExplanationResult, n)

		// Warm-up pass + timed passes (per-pass mean/std and P50/P95/P99 avoid sub-ms Windows timer quantization)
		for i, s := range bi.Samples {
			results[i] = model.Explain(s, 3, true)
		}
		passAvgs := make([]float64, *repeat)
		t0 := time.Now()
		for r := 0; r < *repeat; r++ {
			pStart := time.Now()
			for _, s := range bi.Samples {
				_ = model.Explain(s, 3, false)
			}
			passAvgs[r] = float64(time.Since(pStart).Nanoseconds()) / 1000.0 / float64(n)
		}
		totalElapsed := time.Since(t0)
		totalEvents := float64(n * (*repeat))
		avgUs := float64(totalElapsed.Nanoseconds()) / 1000.0 / totalEvents
		throughput := totalEvents / totalElapsed.Seconds()

		var sumPass, varPass float64
		for _, v := range passAvgs {
			sumPass += v
		}
		meanPass := sumPass / float64(len(passAvgs))
		for _, v := range passAvgs {
			d := v - meanPass
			varPass += d * d
		}
		stdUs := 0.0
		if len(passAvgs) > 1 {
			stdUs = math.Sqrt(varPass / float64(len(passAvgs)-1))
		}
		sortedPasses := make([]float64, len(passAvgs))
		copy(sortedPasses, passAvgs)
		sort.Float64s(sortedPasses)
		pct := func(p float64) float64 {
			if len(sortedPasses) == 0 {
				return 0
			}
			idx := int(math.Round(p * float64(len(sortedPasses)-1)))
			return sortedPasses[idx]
		}

		maxComp := 0.0
		for i := range results {
			if results[i].CompletenessError > maxComp {
				maxComp = results[i].CompletenessError
			}
		}

		bo := BatchOutput{
			ModelVersion:      model.Version,
			NumSamples:        n,
			TotalMicros:       totalElapsed.Microseconds() / int64(*repeat),
			AvgMicrosPerEvent: avgUs,
			StdMicrosPerEvent: stdUs,
			P50Micros:         pct(0.50),
			P95Micros:         pct(0.95),
			P99Micros:         pct(0.99),
			ThroughputPerSec:  throughput,
			MaxCompleteness:   maxComp,
			Results:           results,
		}
		outBytes, _ := json.MarshalIndent(bo, "", "  ")
		if *benchOut != "" {
			if err := os.WriteFile(*benchOut, outBytes, 0644); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		}
		fmt.Printf("[Go Delta-XAI] Evaluated %d events (%d passes): avg %.2f us/event (%.0f events/sec), max_completeness_err=%.2e\n",
			n, *repeat, avgUs, throughput, maxComp)
		return
	}

	fmt.Printf("Loaded model: %s v%s (%d classes, %d features, %d trees)\n",
		model.ModelType, model.Version, model.NumClasses, len(model.FeatureNames), len(model.Trees))

	sample := []float64{
		1, 1, 1, 240, 4.9, 8, 1, 5, 1, 1500, 5.2, 1, 64, 1, 1, 4444, 0, 1, 45, 4.3, 4,
	}
	res := model.Explain(sample, 3, false)
	out, _ := json.MarshalIndent(res, "", "  ")
	fmt.Println(string(out))

	const iters = 10000
	benchStart := time.Now()
	for i := 0; i < iters; i++ {
		_ = model.Explain(sample, 3, false)
	}
	avgUs := float64(time.Since(benchStart).Nanoseconds()) / 1000.0 / float64(iters)
	fmt.Printf("Benchmark (%d runs): avg %.2f us/event (%.0f events/sec)\n", iters, avgUs, 1e6/avgUs)
}
