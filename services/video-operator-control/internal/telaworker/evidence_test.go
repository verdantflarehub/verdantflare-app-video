package telaworker

import "testing"

func TestWindowEvidence(t *testing.T) {
	for log, want := range map[string]any{
		"window_step phase=joint step=1/8 windows=4 ms=15": 4, "window_step phase=joint windows=4\ncontext_window windows=2": nil,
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

func TestProbeSeparatesVideoAndAudio(t *testing.T) {
	raw := []byte(`{"streams":[{"codec_type":"audio","nb_read_frames":"142","channels":2,"sample_rate":"48000","duration":"3.029333"},{"codec_type":"video","nb_read_frames":"73","duration":"3.041667","width":720},{"codec_type":"video","nb_read_frames":"1"}]}`)
	v, n, err := parseProbe(raw)
	if err != nil || n != 73 || v["duration"] != "3.041667" || v["width"] != float64(720) {
		t.Fatal(v, n, err)
	}
	a := v["audio_streams"].([]map[string]any)
	if len(a) != 1 || a[0]["sample_rate"] != "48000" || a[0]["duration"] != "3.029333" || a[0]["channels"] != float64(2) {
		t.Fatal(a)
	}
	v, _, err = parseProbe([]byte(`{"streams":[{"codec_type":"video","nb_read_frames":"1"}]}`))
	if err != nil || len(v["audio_streams"].([]map[string]any)) != 0 {
		t.Fatal(v, err)
	}
	for _, bad := range []string{`{}`, `{"streams":[{"codec_type":"audio","nb_read_frames":"142"}]}`, `{"streams":[{"codec_type":"video","nb_read_frames":"0"}]}`} {
		if _, _, err := parseProbe([]byte(bad)); err == nil {
			t.Fatal(bad)
		}
	}
}
