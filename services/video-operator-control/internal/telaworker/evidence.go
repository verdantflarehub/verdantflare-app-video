package telaworker

import (
	"strconv"
	"strings"
)

// Only retain explicit window counts, never the prompt or raw engine logs.
type windowEvidence struct {
	line      []byte
	overflow  bool
	count     int
	ambiguous bool
}

func (e *windowEvidence) Write(p []byte) (int, error) {
	for _, ch := range p {
		if ch == '\n' || ch == '\r' {
			e.finishLine()
			continue
		}
		if len(e.line) >= 8192 {
			e.overflow = true
			continue
		}
		e.line = append(e.line, ch)
	}
	return len(p), nil
}
func (e *windowEvidence) finishLine() {
	if strings.HasPrefix(string(e.line), "context_window ") || strings.HasPrefix(string(e.line), "window_step phase=joint ") {
		if e.overflow {
			e.ambiguous = true
		}
		for _, field := range strings.Fields(string(e.line)) {
			if raw, ok := strings.CutPrefix(field, "windows="); ok {
				n, err := strconv.Atoi(raw)
				if err != nil || n <= 0 || e.count != 0 && e.count != n {
					e.ambiguous = true
				}
				e.count = n
			}
		}
	}
	e.line = e.line[:0]
	e.overflow = false
}
func (e *windowEvidence) observed() any {
	e.finishLine()
	if e.ambiguous || e.count == 0 {
		return nil
	}
	return e.count
}
