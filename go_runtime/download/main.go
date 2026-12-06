package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type TreeEntry struct {
	Path string `json:"path"`
	Type string `json:"type"`
	Size int64  `json:"size"`
}

type TreeResp struct {
	Tree []TreeEntry `json:"tree"`
}

type DownloadJob struct {
	Source   string // "otrf" or "splunk"
	RepoPath string
	DestPath string
}

type lfsObjReq struct {
	Oid  string `json:"oid"`
	Size int64  `json:"size"`
}
type lfsBatchReq struct {
	Operation string      `json:"operation"`
	Transfers []string    `json:"transfers"`
	Objects   []lfsObjReq `json:"objects"`
}
type lfsBatchResp struct {
	Objects []struct {
		Actions map[string]struct {
			Href   string            `json:"href"`
			Header map[string]string `json:"header"`
		} `json:"actions"`
	} `json:"objects"`
}

var httpClient = &http.Client{
	Timeout: 300 * time.Second,
}

func parseLFSPointer(b []byte) (string, int64, bool) {
	s := string(b)
	if !strings.HasPrefix(s, "version https://git-lfs.github.com/spec/v1") {
		return "", 0, false
	}
	var oid string
	var size int64
	for _, line := range strings.Split(s, "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "oid sha256:") {
			oid = strings.TrimPrefix(line, "oid sha256:")
		} else if strings.HasPrefix(line, "size ") {
			size, _ = strconv.ParseInt(strings.TrimPrefix(line, "size "), 10, 64)
		}
	}
	return oid, size, oid != "" && size > 0
}

func fetchViaLFSBatch(repo, oid string, size int64, dest string) (int64, error) {
	reqPayload := lfsBatchReq{
		Operation: "download",
		Transfers: []string{"basic"},
		Objects:   []lfsObjReq{{Oid: oid, Size: size}},
	}
	bodyBytes, _ := json.Marshal(reqPayload)
	url := fmt.Sprintf("https://github.com/%s.git/info/lfs/objects/batch", repo)
	req, err := http.NewRequest("POST", url, bytes.NewReader(bodyBytes))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Accept", "application/vnd.git-lfs+json")
	req.Header.Set("Content-Type", "application/vnd.git-lfs+json")

	resp, err := httpClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return 0, fmt.Errorf("lfs batch status %d", resp.StatusCode)
	}
	var br lfsBatchResp
	if err := json.NewDecoder(resp.Body).Decode(&br); err != nil {
		return 0, err
	}
	if len(br.Objects) == 0 {
		return 0, fmt.Errorf("empty lfs batch objects")
	}
	dl, ok := br.Objects[0].Actions["download"]
	if !ok || dl.Href == "" {
		return 0, fmt.Errorf("no download href in lfs batch")
	}

	dlReq, err := http.NewRequest("GET", dl.Href, nil)
	if err != nil {
		return 0, err
	}
	for k, v := range dl.Header {
		dlReq.Header.Set(k, v)
	}
	dlResp, err := httpClient.Do(dlReq)
	if err != nil {
		return 0, err
	}
	defer dlResp.Body.Close()
	if dlResp.StatusCode != 200 {
		return 0, fmt.Errorf("lfs download status %d", dlResp.StatusCode)
	}
	if err := os.MkdirAll(filepath.Dir(dest), 0755); err != nil {
		return 0, err
	}
	tmp := dest + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return 0, err
	}
	n, err := io.Copy(f, dlResp.Body)
	f.Close()
	if err != nil {
		_ = os.Remove(tmp)
		return 0, err
	}
	if err := os.Rename(tmp, dest); err != nil {
		return 0, err
	}
	return n, nil
}

func downloadOne(job DownloadJob, maxFileSize int64) (int64, bool, error) {
	if st, err := os.Stat(job.DestPath); err == nil && st.Size() > 250 {
		return st.Size(), true, nil
	}
	repo := "OTRF/Security-Datasets"
	if job.Source == "splunk" {
		repo = "splunk/attack_data"
	}
	rawURL := fmt.Sprintf("https://raw.githubusercontent.com/%s/master/%s", repo, job.RepoPath)

	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		if attempt > 0 {
			time.Sleep(time.Duration(attempt*2) * time.Second)
		}
		resp, err := httpClient.Get(rawURL)
		if err != nil {
			lastErr = err
			continue
		}
		if resp.StatusCode != 200 {
			resp.Body.Close()
			lastErr = fmt.Errorf("HTTP %d", resp.StatusCode)
			continue
		}

		// Read first 512 bytes to check if LFS pointer
		head := make([]byte, 512)
		nHead, readErr := io.ReadFull(resp.Body, head)
		if readErr != nil && readErr != io.EOF && readErr != io.ErrUnexpectedEOF {
			resp.Body.Close()
			lastErr = readErr
			continue
		}
		head = head[:nHead]

		if oid, lfsSize, isLFS := parseLFSPointer(head); isLFS {
			resp.Body.Close()
			if maxFileSize > 0 && lfsSize > maxFileSize {
				return 0, false, nil // skip oversized file cleanly
			}
			written, err := fetchViaLFSBatch(repo, oid, lfsSize, job.DestPath)
			if err != nil {
				lastErr = err
				continue
			}
			return written, false, nil
		}

		if err := os.MkdirAll(filepath.Dir(job.DestPath), 0755); err != nil {
			resp.Body.Close()
			return 0, false, err
		}
		tmp := job.DestPath + ".tmp"
		f, err := os.Create(tmp)
		if err != nil {
			resp.Body.Close()
			return 0, false, err
		}
		w1, err1 := f.Write(head)
		w2, err2 := io.Copy(f, resp.Body)
		f.Close()
		resp.Body.Close()
		if err1 != nil || err2 != nil {
			_ = os.Remove(tmp)
			if err1 != nil {
				lastErr = err1
			} else {
				lastErr = err2
			}
			continue
		}
		if err := os.Rename(tmp, job.DestPath); err != nil {
			return 0, false, err
		}
		return int64(w1) + w2, false, nil
	}
	return 0, false, lastErr
}

func buildJobs() ([]DownloadJob, []DownloadJob) {
	// 1. OTRF jobs
	var otrfJobs []DownloadJob
	b1, _ := os.ReadFile(`datasets/manifests/otrf_tree.json`)
	var otrf TreeResp
	_ = json.Unmarshal(b1, &otrf)

	for _, e := range otrf.Tree {
		if e.Type != "blob" {
			continue
		}
		lp := strings.ToLower(e.Path)
		isMeta := (strings.HasSuffix(lp, ".yaml") || strings.HasSuffix(lp, ".yml")) &&
			(strings.Contains(lp, "sdwin") || strings.Contains(lp, "windows"))
		isHostData := strings.HasPrefix(lp, "datasets/") && strings.Contains(lp, "windows") &&
			(strings.HasSuffix(lp, ".zip") || strings.HasSuffix(lp, ".tar.gz")) &&
			!strings.Contains(lp, "/network/") && !strings.Contains(lp, "_pcap")

		if isMeta || isHostData {
			dest := filepath.Join("datasets", "raw", "otrf", filepath.FromSlash(e.Path))
			otrfJobs = append(otrfJobs, DownloadJob{
				Source:   "otrf",
				RepoPath: e.Path,
				DestPath: dest,
			})
		}
	}

	// 2. Splunk jobs (interleaved round-robin across techniques so every technique gets rich coverage)
	b2, _ := os.ReadFile(`datasets/manifests/splunk_tree.json`)
	var splunk TreeResp
	_ = json.Unmarshal(b2, &splunk)

	// Priority core 9 MITRE families from delta-xai.go + complementary Windows endpoint techniques
	priorityTechs := []string{
		"T1059.001", "T1059.003", "T1059.005", "T1059.007",
		"T1218", "T1204.002", "T1027", "T1036", "T1547.001",
		"T1003.001", "T1003.002", "T1003.003",
		"T1571", "T1071.004", "T1071.001", "T1090", "T1105",
		"T1562.001", "T1070.001", "T1053.005", "T1543.003", "T1490",
	}

	// All Windows endpoint MITRE techniques + APT simulations in splunk/attack_data
	byTech := map[string][]DownloadJob{}
	var archiveJobs []DownloadJob
	for _, e := range splunk.Tree {
		if e.Type != "blob" {
			continue
		}
		lp := strings.ToLower(e.Path)
		if strings.Contains(lp, "linux") || strings.Contains(lp, "aws") || strings.Contains(lp, "gcp") || strings.Contains(lp, "azure") || strings.Contains(lp, "o365") || strings.Contains(lp, "macos") || strings.Contains(lp, "crowdstrike") || strings.Contains(lp, "suricata") || strings.Contains(lp, "zeek") || strings.Contains(lp, "palo") {
			continue
		}
		dest := filepath.Join("datasets", "raw", "splunk", filepath.FromSlash(e.Path))

		if (strings.HasSuffix(lp, ".tar.gz") || strings.HasSuffix(lp, ".zip")) && strings.HasPrefix(lp, "datasets/attack_techniques/") {
			archiveJobs = append(archiveJobs, DownloadJob{Source: "splunk", RepoPath: e.Path, DestPath: dest})
			continue
		}
		if strings.HasPrefix(lp, "datasets/apt_simulations/") && strings.HasSuffix(lp, ".log") && (strings.Contains(lp, "sysmon") || strings.Contains(lp, "powershell") || strings.Contains(lp, "security")) {
			byTech["APT_SIM"] = append(byTech["APT_SIM"], DownloadJob{Source: "splunk", RepoPath: e.Path, DestPath: dest})
			continue
		}
		if !strings.HasPrefix(lp, "datasets/attack_techniques/") {
			continue
		}
		parts := strings.Split(e.Path, "/")
		if len(parts) < 3 {
			continue
		}
		tech := parts[2]
		if strings.HasSuffix(lp, ".log") && (strings.Contains(lp, "sysmon") || strings.Contains(lp, "powershell") || strings.Contains(lp, "dns") || strings.Contains(lp, "windows-security")) {
			byTech[tech] = append(byTech[tech], DownloadJob{Source: "splunk", RepoPath: e.Path, DestPath: dest})
		}
	}

	coreSet := map[string]bool{}
	for _, p := range priorityTechs {
		coreSet[p] = true
	}
	var coreKeys, extraKeys []string
	for k := range byTech {
		isCore := coreSet[k]
		if !isCore {
			for _, p := range priorityTechs {
				if strings.HasPrefix(k, p+".") || (p == "T1218" && strings.HasPrefix(k, "T1218")) || (p == "T1027" && strings.HasPrefix(k, "T1027")) || (p == "T1036" && strings.HasPrefix(k, "T1036")) {
					isCore = true
					break
				}
			}
		}
		if isCore {
			coreKeys = append(coreKeys, k)
		} else {
			extraKeys = append(extraKeys, k)
		}
	}
	sort.Strings(coreKeys)
	sort.Strings(extraKeys)
	orderedTechs := append(coreKeys, extraKeys...)

	var splunkJobs []DownloadJob
	splunkJobs = append(splunkJobs, archiveJobs...)
	for round := 0; round < 30; round++ {
		for _, tk := range orderedTechs {
			if round < len(byTech[tk]) {
				splunkJobs = append(splunkJobs, byTech[tk][round])
			}
		}
	}
	return otrfJobs, splunkJobs
}

func runPool(label string, jobs []DownloadJob, workers int, maxFileBytes int64, maxTotalBytes int64) {
	var totalBytes int64
	var okCount, skipCount, errCount int64
	ch := make(chan DownloadJob, len(jobs))
	for _, j := range jobs {
		ch <- j
	}
	close(ch)

	var wg sync.WaitGroup
	start := time.Now()
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for job := range ch {
				if maxTotalBytes > 0 && atomic.LoadInt64(&totalBytes) >= maxTotalBytes && strings.HasSuffix(job.RepoPath, ".log") {
					atomic.AddInt64(&skipCount, 1)
					continue
				}
				n, cached, err := downloadOne(job, maxFileBytes)
				if err != nil {
					atomic.AddInt64(&errCount, 1)
					fmt.Printf("[%s ERR] %s: %v\n", label, job.RepoPath, err)
					continue
				}
				if n == 0 && !cached {
					atomic.AddInt64(&skipCount, 1)
					continue
				}
				atomic.AddInt64(&okCount, 1)
				nb := atomic.AddInt64(&totalBytes, n)
				done := atomic.LoadInt64(&okCount)
				if done%25 == 0 {
					fmt.Printf("[%s] %d/%d downloaded (%.1f MB)...\n", label, done, len(jobs), float64(nb)/(1024*1024))
				}
			}
		}()
	}
	wg.Wait()
	fmt.Printf("=== %s DONE in %.1fs: ok=%d skipped=%d errors=%d total=%.2f MB ===\n",
		label, time.Since(start).Seconds(), okCount, skipCount, errCount, float64(totalBytes)/(1024*1024))
}

func downloadDatasetsMain() {
	otrfJobs, splunkJobs := buildJobs()
	fmt.Printf("Prepared %d OTRF jobs and %d Splunk jobs\n", len(otrfJobs), len(splunkJobs))
	// OTRF already cached locally (skips existing files > 250B instantly)
	runPool("OTRF", otrfJobs, 8, 60*1024*1024, 0)
	// Download Splunk with 4 workers + 300s timeout; cap at 260MB raw (~150k+ events > 95k needed)
	runPool("SPLUNK", splunkJobs, 4, 35*1024*1024, 260*1024*1024)
}

func main() { downloadDatasetsMain() }
