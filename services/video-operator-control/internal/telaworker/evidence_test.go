package telaworker

import "testing"

func TestWindowEvidence(t *testing.T) {
	for log, want := range map[string]any{
		"prompt windows=5": nil, "context_window windows=1\n": 1,
		"context_window stride=17 windows=3":                 3,
		"context_window windows=2\ncontext_window windows=1": nil,
		"context_window windows=0":                           nil,
		"context_window windows=3px":                         nil,
	} {
		var e windowEvidence
		for _, b := range []byte(log) {
			e.Write([]byte{b})
		}
		if got := e.observed(); got != want {
			t.Fatal(log, got)
		}
	}
}
