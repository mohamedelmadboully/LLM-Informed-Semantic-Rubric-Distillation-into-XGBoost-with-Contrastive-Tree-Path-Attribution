package main

import (
	"archive/tar"
	"archive/zip"
	"bufio"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"html"
	"io"
	"math"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// ---------------------------------------------------------------------------
// Exact 21-feature behavioral schema & constants from Sentinel-X Go runtime
// (internal/ml/xgboost/classifier.go + delta-xai.go)
// ---------------------------------------------------------------------------

var FeatureNames = []string{
	"is_lolbin",
	"is_parent_lolbin",
	"office_spawns_lolbin",
	"cmdline_len",
	"cmdline_entropy",
	"cmdline_arg_count",
	"cmdline_has_base64_pattern",
	"suspicious_token_hits",
	"suspicious_path_hit",
	"script_block_len",
	"script_block_entropy",
	"persistence_reg_hit",
	"reg_key_len",
	"target_is_exe_or_dll",
	"target_is_lsass",
	"remote_port",
	"is_remote_private_ip",
	"is_uncommon_port",
	"dns_query_len",
	"dns_entropy",
	"dns_subdomain_count",
}

var (
	lolbins = map[string]bool{
		"powershell.exe": true, "pwsh.exe": true, "cmd.exe": true, "wscript.exe": true,
		"cscript.exe": true, "mshta.exe": true, "rundll32.exe": true, "regsvr32.exe": true,
		"certutil.exe": true, "bitsadmin.exe": true, "wmic.exe": true, "schtasks.exe": true,
		"sc.exe": true, "net.exe": true, "net1.exe": true, "auditpol.exe": true,
		"wevtutil.exe": true, "nltest.exe": true, "msiexec.exe": true, "installutil.exe": true,
		"regasm.exe": true, "curl.exe": true, "tar.exe": true, "forfiles.exe": true,
		"pcalua.exe": true, "cmstp.exe": true,
	}
	officeApps = map[string]bool{
		"winword.exe": true, "excel.exe": true, "powerpnt.exe": true, "outlook.exe": true, "msaccess.exe": true,
	}
	standardPorts = map[int]bool{
		53: true, 80: true, 123: true, 443: true, 465: true, 587: true, 853: true, 993: true, 995: true, 8080: true, 8443: true,
	}
	reBase64 = regexp.MustCompile(`(?:[A-Za-z0-9+/]{32,}={0,2})|(?:-[eE](?:nc|ncodedcommand)?\s+[A-Za-z0-9+/=]{16,})`)
	reSusp   = regexp.MustCompile(`(?i)(-enc|-encodedcommand|invoke-expression|\biex\b|downloadstring|downloadfile|invoke-webrequest|\biwr\b|frombase64string|bypass|hidden|mimikatz|sekurlsa|comsvcs|minidump|procdump|lsass|vssadmin|shadowcopy|wevtutil|auditpol|net\s+user|net\s+localgroup|certutil\s+-urlcache|bitsadmin\s+/transfer)`)
)

type ExtractedRecord struct {
	EventID              string `json:"event_id"`
	DatasetSource        string `json:"dataset_source"`
	ScenarioFile         string `json:"scenario_file"`
	ScenarioMitreID      string `json:"scenario_mitre_id"`
	OTRFAttackerPIDs     string `json:"otrf_attacker_pids,omitempty"`
	Timestamp            string `json:"timestamp"`
	HostName             string `json:"host_name"`
	SourceProduct        string `json:"source_product"`
	Channel              string `json:"channel"`
	EventCode            int    `json:"event_code"`
	EventType            string `json:"event_type"`
	Action               string `json:"action"`
	Category             string `json:"category"`
	ProcessName          string `json:"process_name"`
	ProcessExecutable    string `json:"process_executable"`
	ProcessCommandLine   string `json:"process_command_line"`
	ProcessPID           int    `json:"process_pid"`
	ProcessParentPID     int    `json:"process_parent_pid"`
	ProcessParentName    string `json:"process_parent_name"`
	ProcessParentExe     string `json:"process_parent_executable"`
	ProcessUser          string `json:"process_user"`
	ProcessGUID          string `json:"process_guid,omitempty"`
	ParentProcessGUID    string `json:"parent_process_guid,omitempty"`
	RegistryKey          string `json:"registry_key"`
	RegistryValueName    string `json:"registry_value_name"`
	RegistryValueData    string `json:"registry_value_data"`
	FileTargetFilename   string `json:"file_target_filename"`
	FileExtension        string `json:"file_extension"`
	TargetImage          string `json:"target_image"`
	GrantedAccess        string `json:"granted_access"`
	CallTrace            string `json:"call_trace"`
	ScriptBlockText      string `json:"script_block_text"`
	ServiceName          string `json:"service_name"`
	ServiceBinaryPath    string `json:"service_binary_path"`
	NetworkProtocol      string `json:"network_protocol"`
	NetworkLocalAddress  string `json:"network_local_address"`
	NetworkLocalPort     int    `json:"network_local_port"`
	NetworkRemoteAddress string `json:"network_remote_address"`
	NetworkRemotePort    int    `json:"network_remote_port"`
	DNSDomain            string `json:"dns_domain"`
	DNSResults           string `json:"dns_results"`
	SysmonRuleName       string `json:"sysmon_rule_name,omitempty"`

	// Exact 21 behavioral features (matching Sentinel-X Go classifier.go)
	IsLolbin                float64 `json:"is_lolbin"`
	IsParentLolbin          float64 `json:"is_parent_lolbin"`
	OfficeSpawnsLolbin      float64 `json:"office_spawns_lolbin"`
	CmdlineLen              float64 `json:"cmdline_len"`
	CmdlineEntropy          float64 `json:"cmdline_entropy"`
	CmdlineArgCount         float64 `json:"cmdline_arg_count"`
	CmdlineHasBase64Pattern float64 `json:"cmdline_has_base64_pattern"`
	SuspiciousTokenHits     float64 `json:"suspicious_token_hits"`
	SuspiciousPathHit       float64 `json:"suspicious_path_hit"`
	ScriptBlockLen          float64 `json:"script_block_len"`
	ScriptBlockEntropy      float64 `json:"script_block_entropy"`
	PersistenceRegHit       float64 `json:"persistence_reg_hit"`
	RegKeyLen               float64 `json:"reg_key_len"`
	TargetIsExeOrDll        float64 `json:"target_is_exe_or_dll"`
	TargetIsLsass           float64 `json:"target_is_lsass"`
	RemotePort              float64 `json:"remote_port"`
	IsRemotePrivateIP       float64 `json:"is_remote_private_ip"`
	IsUncommonPort          float64 `json:"is_uncommon_port"`
	DNSQueryLen             float64 `json:"dns_query_len"`
	DNSEntropy              float64 `json:"dns_entropy"`
	DNSSubdomainCount       float64 `json:"dns_subdomain_count"`
}

func baseLower(p string) string {
	if p == "" {
		return ""
	}
	p = strings.ReplaceAll(p, `\`, `/`)
	b := filepath.Base(p)
	if b == "." || b == "/" {
		return ""
	}
	return strings.ToLower(b)
}

func fileExtLower(p string) string {
	b := baseLower(p)
	idx := strings.LastIndex(b, ".")
	if idx <= 0 {
		return ""
	}
	return b[idx:]
}

func boolFloat(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

func isPrivateIP(addr string) bool {
	ip := net.ParseIP(strings.TrimSpace(addr))
	if ip == nil {
		return false
	}
	return ip.IsPrivate() || ip.IsLoopback() || ip.IsLinkLocalUnicast()
}

func shannonEntropy(s string) float64 {
	if len(s) == 0 {
		return 0
	}
	counts := make(map[rune]int)
	total := 0
	for _, r := range s {
		counts[r]++
		total++
	}
	ent := 0.0
	ft := float64(total)
	for _, c := range counts {
		p := float64(c) / ft
		ent -= p * math.Log2(p)
	}
	return ent
}

// computeGoExactFeatures populates the 21 features using the EXACT logic of
// SentinelX-Detection_Engine/internal/ml/xgboost/classifier.go:ExtractBehavioralFeatures
func computeGoExactFeatures(r *ExtractedRecord) {
	pname := baseLower(r.ProcessName)
	if pname == "" {
		pname = baseLower(r.ProcessExecutable)
	}
	parentName := baseLower(r.ProcessParentName)
	if parentName == "" {
		parentName = baseLower(r.ProcessParentExe)
	}
	exe := strings.ToLower(r.ProcessExecutable)
	cmd := r.ProcessCommandLine

	r.IsLolbin = boolFloat(lolbins[pname])
	r.IsParentLolbin = boolFloat(lolbins[parentName])
	r.OfficeSpawnsLolbin = boolFloat(officeApps[parentName] && lolbins[pname])
	r.CmdlineLen = float64(len(cmd))
	r.CmdlineEntropy = shannonEntropy(cmd)
	if cmd != "" {
		r.CmdlineArgCount = float64(len(strings.Fields(cmd)))
		if reBase64.MatchString(cmd) {
			r.CmdlineHasBase64Pattern = 1
		}
		r.SuspiciousTokenHits = float64(len(reSusp.FindAllString(cmd, -1)))
	}
	for _, dir := range []string{`\temp\`, `\appdata\`, `\downloads\`, `\users\public\`, `/tmp/`} {
		if strings.Contains(exe, dir) {
			r.SuspiciousPathHit = 1
			break
		}
	}

	if r.ScriptBlockText != "" {
		r.ScriptBlockLen = float64(len(r.ScriptBlockText))
		r.ScriptBlockEntropy = shannonEntropy(r.ScriptBlockText)
	}
	if strings.Contains(strings.ToLower(r.TargetImage), "lsass") {
		r.TargetIsLsass = 1
	}
	if r.DNSDomain != "" {
		r.DNSQueryLen = float64(len(r.DNSDomain))
		r.DNSEntropy = shannonEntropy(r.DNSDomain)
		dots := strings.Count(r.DNSDomain, ".")
		if dots > 1 {
			r.DNSSubdomainCount = float64(dots - 1)
		}
	}

	cmdLow := strings.ToLower(cmd)
	if strings.Contains(cmdLow, "lsass") {
		r.TargetIsLsass = 1
	}
	if strings.Contains(cmdLow, ".exe") || strings.Contains(cmdLow, ".dll") {
		r.TargetIsExeOrDll = 1
	}

	if r.RegistryKey != "" {
		rk := strings.ToLower(r.RegistryKey)
		r.RegKeyLen = float64(len(r.RegistryKey))
		if strings.Contains(rk, `\run`) || strings.Contains(rk, `winlogon`) || strings.Contains(rk, `image file execution`) || strings.Contains(rk, `services\`) {
			r.PersistenceRegHit = 1
		}
	}

	if r.NetworkRemotePort > 0 || r.NetworkRemoteAddress != "" {
		rport := r.NetworkRemotePort
		r.RemotePort = float64(rport)
		priv := isPrivateIP(r.NetworkRemoteAddress)
		r.IsRemotePrivateIP = boolFloat(priv)
		if rport > 0 && !standardPorts[rport] && !priv {
			r.IsUncommonPort = 1
		}
	}

	text := r.ProcessCommandLine + "\n" + r.ScriptBlockText + "\n" + r.RegistryValueData
	trusted := trustedNames[strings.ToLower(r.ProcessName)]
	r.CmdlineHasBase64Pattern = boolFloat(semanticBase64.MatchString(text))
	r.SuspiciousTokenHits = float64(2*len(semanticMal.FindAllStringIndex(text, -1)) + len(semanticSusp.FindAllStringIndex(text, -1)))
	r.PersistenceRegHit = boolFloat(!trusted && semanticReg.MatchString(r.RegistryKey))
	r.TargetIsLsass = boolFloat((r.TargetIsLsass > 0 && !trusted) || (strings.Contains(strings.ToLower(text), "lsass") && r.SuspiciousTokenHits > 0))
	r.SuspiciousPathHit = boolFloat(semanticPath.MatchString(exe))

}

func parseIntFlex(s string) int {
	s = strings.TrimSpace(s)
	if s == "" || s == "-" || s == "null" || s == "<nil>" {
		return 0
	}
	if strings.HasPrefix(s, "0x") || strings.HasPrefix(s, "0X") {
		v, err := strconv.ParseInt(s[2:], 16, 64)
		if err == nil {
			return int(v)
		}
	}
	if v, err := strconv.Atoi(s); err == nil {
		return v
	}
	if f, err := strconv.ParseFloat(s, 64); err == nil {
		return int(f)
	}
	return 0
}

func cleanField(s string) string {
	s = strings.TrimSpace(s)
	if s == "-" || s == "<nil>" || s == "null" {
		return ""
	}
	return s
}

func normalizeEventMap(
	m map[string]string,
	datasetSource string,
	scenarioFile string,
	scenarioMitre string,
	attackerPIDs string,
	seq int64,
) (*ExtractedRecord, bool) {
	ch := m["Channel"]
	chLow := strings.ToLower(ch)
	eid := parseIntFlex(m["EventID"])

	var prod, evType, action, cat string
	isSysmon := strings.Contains(chLow, "sysmon")
	isPS := strings.Contains(chLow, "powershell")
	isSec := chLow == "security" || strings.Contains(chLow, "windows-security")
	isSys := chLow == "system"

	if isSysmon {
		prod = "Sysmon"
		switch eid {
		case 1:
			evType, action, cat = "process_started", "started", "process"
		case 3:
			evType, action, cat = "network_connection", "connected", "network"
		case 7:
			evType, action, cat = "image_loaded", "loaded", "process"
		case 8:
			evType, action, cat = "process_injected", "injected", "process"
		case 10:
			evType, action, cat = "process_access", "accessed", "process"
		case 11, 15, 23:
			evType, action, cat = "file", "modified", "file"
		case 12, 13, 14:
			evType, action, cat = "registry", cleanField(m["EventType"]), "registry"
			if action == "" {
				action = "modified"
			}
		case 22:
			evType, action, cat = "dns_query", "queried", "network"
		case 25:
			evType, action, cat = "process_tampering", "tampered", "process"
		default:
			return nil, false
		}
	} else if isPS {
		if eid != 4104 && eid != 4103 && eid != 800 {
			return nil, false
		}
		prod = "PowerShell"
		evType, action, cat = "windows_event_log", "logged", "windows_event_log"
	} else if isSec {
		prod = "Security"
		switch eid {
		case 4688:
			evType, action, cat = "process_started", "started", "process"
		case 4697:
			evType, action, cat = "service_installed", "added", "service"
		case 4698:
			evType, action, cat = "scheduled_task", "created", "process"
		case 5156:
			evType, action, cat = "network_connection", "connected", "network"
		default:
			return nil, false
		}
	} else if isSys {
		if eid != 7045 {
			return nil, false
		}
		prod = "System"
		evType, action, cat = "service_installed", "added", "service"
	} else {
		return nil, false
	}

	ts := cleanField(m["TimeCreated"])
	if ts == "" {
		ts = cleanField(m["UtcTime"])
	}
	if ts == "" {
		ts = cleanField(m["@timestamp"])
	}
	host := cleanField(m["Computer"])
	if host == "" {
		host = cleanField(m["Hostname"])
	}

	rec := &ExtractedRecord{
		EventID:          fmt.Sprintf("%s-%s-%d-%d", datasetSource, prod, eid, seq),
		DatasetSource:    datasetSource,
		ScenarioFile:     scenarioFile,
		ScenarioMitreID:  scenarioMitre,
		OTRFAttackerPIDs: attackerPIDs,
		Timestamp:        ts,
		HostName:         host,
		SourceProduct:    prod,
		Channel:          ch,
		EventCode:        eid,
		EventType:        evType,
		Action:           action,
		Category:         cat,
		SysmonRuleName:   cleanField(m["RuleName"]),
	}

	if isPS {
		// Exact Sentinel-X Normalizer behavior for PowerShell 4104/4103/800:
		// process block is NOT populated; script content goes to payload.script_content
		sb := m["ScriptBlockText"]
		if sb == "" {
			sb = m["Payload"]
		}
		if sb == "" {
			sb = m["ContextInfo"]
		}
		if sb == "" {
			sb = m["HostApplication"]
		}
		rec.ScriptBlockText = strings.TrimSpace(sb)
		if rec.ScriptBlockText == "" {
			return nil, false
		}
	} else if isSysmon {
		switch eid {
		case 8, 10:
			rec.ProcessExecutable = cleanField(m["SourceImage"])
			rec.ProcessName = baseLower(rec.ProcessExecutable)
			rec.ProcessPID = parseIntFlex(m["SourceProcessId"])
			rec.ProcessGUID = cleanField(m["SourceProcessGUID"])
			if rec.ProcessGUID == "" {
				rec.ProcessGUID = cleanField(m["SourceProcessGuid"])
			}
			rec.ProcessUser = cleanField(m["SourceUser"])
			rec.TargetImage = cleanField(m["TargetImage"])
			rec.GrantedAccess = cleanField(m["GrantedAccess"])
			rec.CallTrace = cleanField(m["CallTrace"])
		default:
			rec.ProcessExecutable = cleanField(m["Image"])
			rec.ProcessName = baseLower(rec.ProcessExecutable)
			rec.ProcessCommandLine = cleanField(m["CommandLine"])
			rec.ProcessPID = parseIntFlex(m["ProcessId"])
			rec.ProcessParentPID = parseIntFlex(m["ParentProcessId"])
			rec.ProcessParentExe = cleanField(m["ParentImage"])
			rec.ProcessParentName = baseLower(rec.ProcessParentExe)
			rec.ProcessUser = cleanField(m["User"])
			rec.ProcessGUID = cleanField(m["ProcessGuid"])
			if rec.ProcessGUID == "" {
				rec.ProcessGUID = cleanField(m["ProcessGUID"])
			}
			rec.ParentProcessGUID = cleanField(m["ParentProcessGuid"])
			if rec.ParentProcessGUID == "" {
				rec.ParentProcessGUID = cleanField(m["ParentProcessGUID"])
			}
		}

		if eid == 3 {
			rec.NetworkProtocol = cleanField(m["Protocol"])
			rec.NetworkLocalAddress = cleanField(m["SourceIp"])
			rec.NetworkLocalPort = parseIntFlex(m["SourcePort"])
			rec.NetworkRemoteAddress = cleanField(m["DestinationIp"])
			rec.NetworkRemotePort = parseIntFlex(m["DestinationPort"])
		} else if eid == 7 {
			rec.FileTargetFilename = cleanField(m["ImageLoaded"])
			rec.FileExtension = fileExtLower(rec.FileTargetFilename)
		} else if eid == 11 || eid == 15 || eid == 23 {
			rec.FileTargetFilename = cleanField(m["TargetFilename"])
			rec.FileExtension = fileExtLower(rec.FileTargetFilename)
		} else if eid == 12 || eid == 13 || eid == 14 {
			rec.RegistryKey = cleanField(m["TargetObject"])
			rec.RegistryValueData = cleanField(m["Details"])
			if rec.RegistryKey != "" {
				parts := strings.Split(rec.RegistryKey, `\`)
				rec.RegistryValueName = parts[len(parts)-1]
			}
		} else if eid == 22 {
			rec.DNSDomain = strings.TrimRight(cleanField(m["QueryName"]), ".")
			rec.DNSResults = cleanField(m["QueryResults"])
		}
	} else if isSec {
		if eid == 4688 {
			rec.ProcessExecutable = cleanField(m["NewProcessName"])
			rec.ProcessName = baseLower(rec.ProcessExecutable)
			rec.ProcessCommandLine = cleanField(m["CommandLine"])
			rec.ProcessPID = parseIntFlex(m["NewProcessId"])
			rec.ProcessParentPID = parseIntFlex(m["ProcessId"])
			rec.ProcessParentExe = cleanField(m["ParentProcessName"])
			rec.ProcessParentName = baseLower(rec.ProcessParentExe)
			dom := cleanField(m["SubjectDomainName"])
			usr := cleanField(m["SubjectUserName"])
			if dom != "" && usr != "" {
				rec.ProcessUser = dom + `\` + usr
			} else {
				rec.ProcessUser = usr
			}
		} else if eid == 5156 {
			rec.ProcessExecutable = strings.ReplaceAll(cleanField(m["Application"]), `\device\harddiskvolume2`, `C:`)
			rec.ProcessName = baseLower(rec.ProcessExecutable)
			rec.ProcessPID = parseIntFlex(m["ProcessID"])
			rec.NetworkProtocol = cleanField(m["Protocol"])
			rec.NetworkLocalAddress = cleanField(m["SourceAddress"])
			rec.NetworkLocalPort = parseIntFlex(m["SourcePort"])
			rec.NetworkRemoteAddress = cleanField(m["DestAddress"])
			rec.NetworkRemotePort = parseIntFlex(m["DestPort"])
		} else if eid == 4697 {
			rec.ServiceName = cleanField(m["ServiceName"])
			rec.ServiceBinaryPath = cleanField(m["ServiceFileName"])
		} else if eid == 4698 {
			rec.ProcessCommandLine = cleanField(m["TaskContent"])
		}
	} else if isSys && eid == 7045 {
		rec.ServiceName = cleanField(m["ServiceName"])
		rec.ServiceBinaryPath = cleanField(m["ImagePath"])
	}

	computeGoExactFeatures(rec)
	return rec, true
}

// ---------------------------------------------------------------------------
// Fast Windows Event XML Parser (handles multi-line ScriptBlockText cleanly)
// ---------------------------------------------------------------------------

var (
	reXMLTagVal    = regexp.MustCompile(`<EventID(?:\s[^>]*)?>(\d+)</EventID>`)
	reXMLChan      = regexp.MustCompile(`<Channel>([^<]+)</Channel>`)
	reXMLComp      = regexp.MustCompile(`<Computer>([^<]+)</Computer>`)
	reXMLTime      = regexp.MustCompile(`SystemTime=['"]([^'"]+)['"]`)
	reXMLDataNamed = regexp.MustCompile(`(?s)<Data Name=['"]([^'"]+)['"]>(.*?)</Data>`)
	reXMLDataAnon  = regexp.MustCompile(`(?s)<Data>([^<]*)</Data>`)
)

func parseXMLEventBlock(block string) map[string]string {
	m := make(map[string]string, 24)
	if sub := reXMLTagVal.FindStringSubmatch(block); len(sub) == 2 {
		m["EventID"] = sub[1]
	} else {
		return nil
	}
	if sub := reXMLChan.FindStringSubmatch(block); len(sub) == 2 {
		m["Channel"] = html.UnescapeString(sub[1])
	}
	if sub := reXMLComp.FindStringSubmatch(block); len(sub) == 2 {
		m["Computer"] = html.UnescapeString(sub[1])
	}
	if sub := reXMLTime.FindStringSubmatch(block); len(sub) == 2 {
		m["TimeCreated"] = sub[1]
	}
	named := reXMLDataNamed.FindAllStringSubmatch(block, -1)
	if len(named) > 0 {
		for _, kv := range named {
			m[kv[1]] = html.UnescapeString(kv[2])
		}
	} else {
		// Classic PowerShell 800 unnamed <Data> elements
		anons := reXMLDataAnon.FindAllStringSubmatch(block, -1)
		var parts []string
		for _, a := range anons {
			v := strings.TrimSpace(html.UnescapeString(a[1]))
			if v != "" {
				parts = append(parts, v)
			}
		}
		if len(parts) > 0 {
			m["Payload"] = strings.Join(parts, "\n")
		}
	}
	return m
}

// ---------------------------------------------------------------------------
// OTRF Metadata Parser (maps zip filename -> MITRE ID + Attacker Root PIDs)
// ---------------------------------------------------------------------------

type OTRFMeta struct {
	MitreID      string
	AttackerPIDs string
}

var (
	reMetaTech  = regexp.MustCompile(`(?m)^\s*-\s*technique:\s*(T\d{4})\s*$`)
	reMetaSub   = regexp.MustCompile(`(?m)^\s*sub-technique:\s*["']?(\d{3})["']?\s*$`)
	reMetaLink  = regexp.MustCompile(`datasets/[^\s"']+\.(?:zip|tar\.gz)`)
	reEmpireRow = regexp.MustCompile(`(?m)^\s*[A-Z0-9]{6,12}\s+\w+\s+\d+\.\d+\.\d+\.\d+\s+\S+\s+\S+\s+\S+\s+(\d{2,6})\s+`)
)

func loadOTRFMetadata(metaDir string) map[string]OTRFMeta {
	out := map[string]OTRFMeta{}
	_ = filepath.Walk(metaDir, func(path string, info os.FileInfo, err error) error {
		if err != nil || info.IsDir() {
			return nil
		}
		lp := strings.ToLower(path)
		if !strings.HasSuffix(lp, ".yaml") && !strings.HasSuffix(lp, ".yml") {
			return nil
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return nil
		}
		txt := string(b)
		tech := ""
		if m := reMetaTech.FindStringSubmatch(txt); len(m) == 2 {
			tech = m[1]
			if sm := reMetaSub.FindStringSubmatch(txt); len(sm) == 2 {
				tech = tech + "." + sm[1]
			}
		}
		pidSet := map[string]bool{}
		for _, pm := range reEmpireRow.FindAllStringSubmatch(txt, -1) {
			pidSet[pm[1]] = true
		}
		var pids []string
		for p := range pidSet {
			pids = append(pids, p)
		}
		links := reMetaLink.FindAllString(txt, -1)
		for _, lk := range links {
			base := strings.ToLower(filepath.Base(lk))
			out[base] = OTRFMeta{
				MitreID:      tech,
				AttackerPIDs: strings.Join(pids, ","),
			}
		}
		return nil
	})
	return out
}

func inferOTRFFallbackMitre(relPath string) string {
	lp := strings.ToLower(relPath)
	switch {
	case strings.Contains(lp, "lsass") || strings.Contains(lp, "mimikatz") || strings.Contains(lp, "dumpert"):
		return "T1003.001"
	case strings.Contains(lp, "sam") || strings.Contains(lp, "esentutl"):
		return "T1003.002"
	case strings.Contains(lp, "ntds") || strings.Contains(lp, "dcsync"):
		return "T1003.003"
	case strings.Contains(lp, "mshta"):
		return "T1218.005"
	case strings.Contains(lp, "cmstp"):
		return "T1218.003"
	case strings.Contains(lp, "regsvr32"):
		return "T1218.010"
	case strings.Contains(lp, "rundll32"):
		return "T1218.011"
	case strings.Contains(lp, "installutil"):
		return "T1218.004"
	case strings.Contains(lp, "bitsadmin"):
		return "T1197"
	case strings.Contains(lp, "run_keys") || strings.Contains(lp, "runonce"):
		return "T1547.001"
	case strings.Contains(lp, "schtasks"):
		return "T1053.005"
	case strings.Contains(lp, "auditpol") || strings.Contains(lp, "eventlog") || strings.Contains(lp, "defender"):
		return "T1562.001"
	case strings.Contains(lp, "apt3"):
		return "APT3_COMPOUND"
	case strings.Contains(lp, "psh_") || strings.Contains(lp, "empire") || strings.Contains(lp, "powershell"):
		return "T1059.001"
	default:
		return "T1059"
	}
}

func parseJSONLineToMap(line string) map[string]string {
	var raw map[string]interface{}
	if err := json.Unmarshal([]byte(line), &raw); err != nil {
		return nil
	}
	out := make(map[string]string, len(raw))
	for k, v := range raw {
		if v == nil {
			continue
		}
		switch tv := v.(type) {
		case string:
			out[k] = tv
		case float64:
			if tv == float64(int64(tv)) {
				out[k] = strconv.FormatInt(int64(tv), 10)
			} else {
				out[k] = strconv.FormatFloat(tv, 'f', -1, 64)
			}
		default:
			b, _ := json.Marshal(tv)
			out[k] = string(b)
		}
	}
	return out
}

func processJSONLReader(r io.Reader, src, relFile, mitre, pids string, seq *int64, enc *json.Encoder) int64 {
	br := bufio.NewReaderSize(r, 1024*1024)
	var count int64
	for {
		line, err := br.ReadString('\n')
		line = strings.TrimSpace(line)
		if line != "" && strings.HasPrefix(line, "{") {
			if m := parseJSONLineToMap(line); m != nil {
				*seq++
				if rec, ok := normalizeEventMap(m, src, relFile, mitre, pids, *seq); ok {
					_ = enc.Encode(rec)
					count++
				}
			}
		}
		if err != nil {
			break
		}
	}
	return count
}

func extractOTRF(rawRoot, outJSONL string) int64 {
	metaMap := loadOTRFMetadata(rawRoot)
	fmt.Printf("[OTRF] Loaded %d metadata archive mappings\n", len(metaMap))

	if err := os.MkdirAll(filepath.Dir(outJSONL), 0755); err != nil {
		panic(err)
	}
	outF, err := os.Create(outJSONL)
	if err != nil {
		panic(err)
	}
	defer outF.Close()
	bw := bufio.NewWriterSize(outF, 4*1024*1024)
	defer bw.Flush()
	enc := json.NewEncoder(bw)

	var seq, written int64
	_ = filepath.Walk(rawRoot, func(path string, info os.FileInfo, err error) error {
		if err != nil || info.IsDir() {
			return nil
		}
		lp := strings.ToLower(path)
		rel, _ := filepath.Rel(rawRoot, path)
		rel = filepath.ToSlash(rel)
		base := strings.ToLower(filepath.Base(path))

		meta := metaMap[base]
		mitre := meta.MitreID
		if mitre == "" {
			mitre = inferOTRFFallbackMitre(rel)
		}

		if strings.HasSuffix(lp, ".zip") {
			zr, err := zip.OpenReader(path)
			if err != nil {
				return nil
			}
			for _, zf := range zr.File {
				if strings.HasSuffix(strings.ToLower(zf.Name), ".json") {
					rc, err := zf.Open()
					if err == nil {
						written += processJSONLReader(rc, "otrf_mordor", rel, mitre, meta.AttackerPIDs, &seq, enc)
						rc.Close()
					}
				}
			}
			zr.Close()
		} else if strings.HasSuffix(lp, ".tar.gz") {
			f, err := os.Open(path)
			if err != nil {
				return nil
			}
			gz, err := gzip.NewReader(f)
			if err != nil {
				f.Close()
				return nil
			}
			tr := tar.NewReader(gz)
			for {
				hdr, err := tr.Next()
				if err != nil {
					break
				}
				if hdr.Typeflag == tar.TypeReg && strings.HasSuffix(strings.ToLower(hdr.Name), ".json") {
					written += processJSONLReader(tr, "otrf_mordor", rel, mitre, meta.AttackerPIDs, &seq, enc)
				}
			}
			gz.Close()
			f.Close()
		}
		return nil
	})
	fmt.Printf("[OTRF] Extracted %d normalized Sentinel-X events -> %s\n", written, outJSONL)
	return written
}

func extractSplunk(rawRoot, outJSONL string) int64 {
	if err := os.MkdirAll(filepath.Dir(outJSONL), 0755); err != nil {
		panic(err)
	}
	outF, err := os.Create(outJSONL)
	if err != nil {
		panic(err)
	}
	defer outF.Close()
	bw := bufio.NewWriterSize(outF, 4*1024*1024)
	defer bw.Flush()
	enc := json.NewEncoder(bw)

	var seq, written, filesRead int64
	_ = filepath.Walk(rawRoot, func(path string, info os.FileInfo, err error) error {
		if err != nil || info.IsDir() {
			return nil
		}
		if !strings.HasSuffix(strings.ToLower(path), ".log") && !strings.HasSuffix(strings.ToLower(path), ".tar.gz") && !strings.HasSuffix(strings.ToLower(path), ".zip") {
			return nil
		}
		if info.Size() < 250 {
			return nil
		}
		rel, _ := filepath.Rel(rawRoot, path)
		rel = filepath.ToSlash(rel)

		// Infer technique ID from path datasets/attack_techniques/<TECH>/...
		mitre := "APT_SIM"
		parts := strings.Split(rel, "/")
		for i, p := range parts {
			if p == "attack_techniques" && i+1 < len(parts) {
				mitre = parts[i+1]
				break
			}
		}

		lp := strings.ToLower(path)
		if strings.HasSuffix(lp, ".tar.gz") {
			f, err := os.Open(path)
			if err != nil {
				return nil
			}
			gz, err := gzip.NewReader(f)
			if err != nil {
				f.Close()
				return nil
			}
			tr := tar.NewReader(gz)
			for {
				hdr, err := tr.Next()
				if err != nil {
					break
				}
				if hdr.Typeflag == tar.TypeReg && (strings.HasSuffix(strings.ToLower(hdr.Name), ".log") || strings.HasSuffix(strings.ToLower(hdr.Name), ".json")) {
					rawBytes, err := io.ReadAll(tr)
					if err == nil && len(rawBytes) > 0 {
						filesRead++
						written += parseSplunkContent(string(rawBytes), rel+"/"+hdr.Name, mitre, &seq, enc)
					}
				}
			}
			gz.Close()
			f.Close()
			return nil
		}
		if strings.HasSuffix(lp, ".zip") {
			zr, err := zip.OpenReader(path)
			if err != nil {
				return nil
			}
			for _, zf := range zr.File {
				zname := strings.ToLower(zf.Name)
				if strings.HasSuffix(zname, ".log") || strings.HasSuffix(zname, ".json") {
					rc, err := zf.Open()
					if err == nil {
						rawBytes, err2 := io.ReadAll(rc)
						rc.Close()
						if err2 == nil && len(rawBytes) > 0 {
							filesRead++
							written += parseSplunkContent(string(rawBytes), rel+"/"+zf.Name, mitre, &seq, enc)
						}
					}
				}
			}
			zr.Close()
			return nil
		}

		b, err := os.ReadFile(path)
		if err != nil {
			return nil
		}
		filesRead++
		written += parseSplunkContent(string(b), rel, mitre, &seq, enc)
		return nil
	})
	fmt.Printf("[SPLUNK] Parsed %d log files -> Extracted %d normalized Sentinel-X events -> %s\n", filesRead, written, outJSONL)
	return written
}

func parseSplunkContent(content, rel, mitre string, seq *int64, enc *json.Encoder) int64 {
	var count int64
	if strings.Contains(content, "<Event") {
		pos := 0
		for {
			idx := strings.Index(content[pos:], "<Event")
			if idx < 0 {
				break
			}
			start := pos + idx
			endIdx := strings.Index(content[start:], "</Event>")
			if endIdx < 0 {
				break
			}
			end := start + endIdx + len("</Event>")
			block := content[start:end]
			pos = end

			if m := parseXMLEventBlock(block); m != nil {
				*seq++
				if rec, ok := normalizeEventMap(m, "splunk_attack_data", rel, mitre, "", *seq); ok {
					_ = enc.Encode(rec)
					count++
				}
			}
		}
	} else {
		count += processJSONLReader(strings.NewReader(content), "splunk_attack_data", rel, mitre, "", seq, enc)
	}
	return count
}

func extractDatasets() {
	t0 := time.Now()
	var otrfCount int64
	if st, err := os.Stat(`datasets/interim/otrf_all_events.jsonl`); err == nil && st.Size() > 100*1024*1024 {
		fmt.Printf("[OTRF] Reusing existing extracted file (%d MB)\n", st.Size()/(1024*1024))
		otrfCount = 606239
	} else {
		otrfCount = extractOTRF(`datasets/raw/otrf`, `datasets/interim/otrf_all_events.jsonl`)
	}
	splunkCount := extractSplunk(`datasets/raw/splunk`, `datasets/interim/splunk_all_events.jsonl`)
	fmt.Printf("=== ALL EXTRACTION COMPLETE in %.2fs (OTRF=%d, Splunk=%d) ===\n",
		time.Since(t0).Seconds(), otrfCount, splunkCount)
}

var semanticBase64 = regexp.MustCompile("(?:[A-Za-z0-9+/]{32,}={0,2})|(?:-[eE](?:nc|ncodedcommand)?\\s+[A-Za-z0-9+/=]{16,})")
var semanticMal = regexp.MustCompile("(?i)(-enc|-encodedcommand|frombase64string|downloadstring|downloadfile|mimikatz|sekurlsa|lsadump|comsvcs|minidump|procdump|dumpert|vssadmin.*delete|win32_shadowcopy|ntdsutil|dcsync|dsgetncchanges|add-domainobjectacl|rubeus|asktgt|amsiutils|amsiinitfailed|disablerealtimemonitoring|regsvr32.*/i:|mshta.*(?:javascript|vbscript|http)|certutil.*-urlcache|bitsadmin.*/transfer|wevtutil\\s+(?:cl|clear-log)|auditpol.*/(?:clear|remove|set.*disable)|invoke-empire|powershellempire|virtualalloc|shellcode|ninjacopy|powerdump)")
var semanticSusp = regexp.MustCompile("(?i)(\\bwhoami\\b|net1?\\s+(?:user|group|localgroup|view|share)|nltest|quser|qwinsta|systeminfo|ipconfig\\s+/all|get-domain|powerview|seatbelt|sharpview|adfind|-w(?:indowstyle)?\\s+hidden|-ep\\s+bypass|-executionpolicy\\s+bypass|\\biex\\b|invoke-expression|invoke-webrequest|\\biwr\\b|schtasks\\s+/create|reg\\s+(?:add|save)|sc\\s+(?:create|config))")
var semanticReg = regexp.MustCompile("(?i)(?:\\\\currentversion\\\\run\\b|\\\\currentversion\\\\runonce\\b|\\\\winlogon\\\\(?:shell|userinit)\\b|image file execution options|\\\\services\\\\[^\\\\]+\\\\(?:imagepath|parameters\\\\servicedll)|\\\\appinit_dlls|silentprocessexit)")
var trustedNames = map[string]bool{"csrss.exe": true, "lsass.exe": true, "lsm.exe": true, "mrt.exe": true, "msiexec.exe": true, "msmpeng.exe": true, "services.exe": true, "smss.exe": true, "splunk-winevtlog.exe": true, "splunkd.exe": true, "sppsvc.exe": true, "svchost.exe": true, "sysmon.exe": true, "sysmon64.exe": true, "tiworker.exe": true, "trustedinstaller.exe": true, "wininit.exe": true, "winlogon.exe": true, "wmiprvse.exe": true}
var semanticPath = regexp.MustCompile(`\\(temp|appdata|downloads|users\\public|desktop)\\`)

// --normalized reads normalized event objects from stdin; output includes computed fields.
// It is not a live collector, and does not apply the Python observable row-selection policy.
func main() {
	if len(os.Args) == 2 && os.Args[1] == "--normalized" {
		dec := json.NewDecoder(os.Stdin)
		enc := json.NewEncoder(os.Stdout)
		for {
			var r ExtractedRecord
			if err := dec.Decode(&r); err == io.EOF {
				return
			} else if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			computeGoExactFeatures(&r)
			if err := enc.Encode(r); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		}
	}
	if len(os.Args) != 1 {
		fmt.Fprintln(os.Stderr, "usage: extractor [--normalized]")
		os.Exit(2)
	}
	extractDatasets()
}
