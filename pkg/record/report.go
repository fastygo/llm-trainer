package record

import (
	"bufio"
	"fmt"
	"io"
	"strings"
)

// Report is the result of validating a JSONL stream (CLI, REST, MCP).
type Report struct {
	File     string  `json:"file,omitempty"`
	Valid    bool    `json:"valid"`
	Accepted int     `json:"accepted"`
	Rejected int     `json:"rejected"`
	Issues   []Issue `json:"issues,omitempty"`
}

// ValidateJSONL checks every non-empty line. It does not import data.
func ValidateJSONL(r io.Reader, filename string) Report {
	rep := Report{File: filename, Valid: true}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 4<<20)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		rec, err := ValidateJSON([]byte(line))
		if err != nil {
			rep.Valid = false
			rep.Rejected++
			id := rec.ID
			rep.Issues = append(rep.Issues, Issue{Line: lineNo, ID: id, Reason: err.Error()})
			continue
		}
		rep.Accepted++
	}
	if err := sc.Err(); err != nil {
		rep.Valid = false
		rep.Issues = append(rep.Issues, Issue{Line: lineNo, Reason: "failed to read JSONL: " + err.Error()})
	}
	if rep.Rejected == 0 && len(rep.Issues) == 0 && rep.Accepted == 0 {
		// empty file is valid JSONL with zero records
		rep.Valid = true
	}
	return rep
}

// FormatHuman is the default CLI output: line-numbered errors, summary last.
func (r Report) FormatHuman() string {
	var b strings.Builder
	src := r.File
	if src == "" {
		src = "-"
	}
	for _, iss := range r.Issues {
		id := iss.ID
		if id != "" {
			id = " id " + id
		}
		fmt.Fprintf(&b, "%s:%d:%s %s\n", src, iss.Line, id, iss.Reason)
	}
	fmt.Fprintf(&b, "%s: %d accepted, %d rejected\n", src, r.Accepted, r.Rejected)
	return b.String()
}
