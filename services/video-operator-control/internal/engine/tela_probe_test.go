package engine

import "testing"

func TestTelaProbe(t *testing.T) {
	for _, tc := range []struct {
		raw   string
		count int
		audio bool
	}{
		{`{"streams":[{"codec_type":"audio"},{"codec_type":"video","nb_read_frames":"90"}]}`, 90, true},
		{`{"streams":[{"codec_type":"video","nb_read_frames":"73"}]}`, 73, false},
		{`{"streams":[{"codec_type":"video","nb_read_frames":"N/A"}]}`, 0, false},
		{`{}`, 0, false},
	} {
		n, a, e := parseTelaProbe([]byte(tc.raw))
		if n != tc.count || a != tc.audio || (e != nil) != (tc.count == 0) {
			t.Fatal(n, a, e)
		}
	}
}
