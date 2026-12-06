// Go runtime latency benchmark (same tree-walk + softmax + Delta-XAI as delta-xai.go)
// Usage: go run ./scripts/bench_go models/xgb_baseline_v1.json results/test_features.csv
package main

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"time"
)

type Node struct {
	ID        int       `json:"id"`
	Feature   int       `json:"feature"`
	Threshold float64   `json:"threshold"`
	Left      int       `json:"left"`
	Right     int       `json:"right"`
	Value     []float64 `json:"value"`
	ev        float64
}
type Tree struct {
	Class int    `json:"class"`
	Nodes []Node `json:"nodes"`
	idx   map[int]int
}
type Model struct {
	BaseScore    []float64 `json:"base_score"`
	FeatureNames []string  `json:"feature_names"`
	Trees        []Tree    `json:"trees"`
}

func (t *Tree) n(id int) *Node {
	if i, ok := t.idx[id]; ok {
		return &t.Nodes[i]
	}
	return nil
}
func (t *Tree) expv(n *Node) float64 {
	if n.Left == -1 {
		n.ev = n.Value[t.Class]
		return n.ev
	}
	n.ev = 0.5 * (t.expv(t.n(n.Left)) + t.expv(t.n(n.Right)))
	return n.ev
}

func (m *Model) explain(x []float64) (int, []float64) {
	logits := make([]float64, 3)
	attr := make([][]float64, 3)
	for c := range attr {
		attr[c] = make([]float64, len(x))
	}
	for i := range m.Trees {
		t := &m.Trees[i]
		cur := t.n(0)
		for cur.Left != -1 {
			nx := t.n(cur.Right)
			if x[cur.Feature] < cur.Threshold {
				nx = t.n(cur.Left)
			}
			attr[t.Class][cur.Feature] += nx.ev - cur.ev
			cur = nx
		}
		logits[t.Class] += cur.Value[t.Class]
	}
	mx := math.Max(logits[0], math.Max(logits[1], logits[2]))
	s := 0.0
	for c := range logits {
		logits[c] = math.Exp(logits[c] - mx)
		s += logits[c]
	}
	best := 0
	for c := range logits {
		logits[c] /= s
		if logits[c] > logits[best] {
			best = c
		}
	}
	return best, logits
}

func main() {
	raw, _ := os.ReadFile(os.Args[1])
	var m Model
	if err := json.Unmarshal(raw, &m); err != nil {
		panic(err)
	}
	for i := range m.Trees {
		t := &m.Trees[i]
		t.idx = map[int]int{}
		for j := range t.Nodes {
			t.idx[t.Nodes[j].ID] = j
		}
		t.expv(t.n(0))
	}
	f, _ := os.Open(os.Args[2])
	rows, _ := csv.NewReader(f).ReadAll()
	X := make([][]float64, 0, len(rows)-1)
	for _, r := range rows[1:] {
		v := make([]float64, len(r))
		for j, s := range r {
			v[j], _ = strconv.ParseFloat(s, 64)
		}
		X = append(X, v)
	}
	lat := make([]float64, len(X))
	t0 := time.Now()
	for i, x := range X {
		s := time.Now()
		m.explain(x)
		lat[i] = float64(time.Since(s).Nanoseconds()) / 1000
	}
	total := time.Since(t0).Seconds()
	sort.Float64s(lat)
	pct := func(p float64) float64 { return lat[int(p*float64(len(lat)-1))] }
	out := map[string]any{
		"model": os.Args[1], "trees": len(m.Trees), "events": len(X),
		"total_seconds": total, "throughput_events_per_sec": float64(len(X)) / total,
		"latency_us_predict_plus_delta_xai": map[string]float64{"p50": pct(.5), "p95": pct(.95), "p99": pct(.99), "max": lat[len(lat)-1]},
	}
	b, _ := json.MarshalIndent(out, "", "  ")
	fmt.Println(string(b))
}
