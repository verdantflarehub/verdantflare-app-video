package telaworker

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"time"
)

type Renderer struct{ Inventory, Artifacts, Work string }

func probe(ctx context.Context, path string) (map[string]any, int, error) {
	raw, err := exec.CommandContext(ctx, "ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,width,height,avg_frame_rate,nb_read_frames,duration,sample_rate,channels", "-of", "json", path).Output()
	if err != nil {
		return nil, 0, err
	}
	return parseProbe(raw)
}

func parseProbe(raw []byte) (map[string]any, int, error) {
	var data struct{ Streams []map[string]any }
	if json.Unmarshal(raw, &data) != nil {
		return nil, 0, errors.New("invalid media probe")
	}
	var s map[string]any
	audio := make([]map[string]any, 0)
	for _, stream := range data.Streams {
		switch stream["codec_type"] {
		case "video":
			if s == nil {
				s = stream
			}
		case "audio":
			delete(stream, "avg_frame_rate")
			audio = append(audio, stream)
		}
	}
	if s == nil {
		return nil, 0, errors.New("missing video stream")
	}
	s["audio_streams"] = audio
	n, err := strconv.Atoi(fmt.Sprint(s["nb_read_frames"]))
	if err != nil || n < 1 {
		return nil, 0, errors.New("no decoded frames")
	}
	return s, n, nil
}
func checksum(path string) (string, error) {
	f, e := os.Open(path)
	if e != nil {
		return "", e
	}
	defer f.Close()
	h := sha256.New()
	if _, e = io.Copy(h, f); e != nil {
		return "", e
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}
func (r Renderer) stage(dir, project, id, field, kind, digest string) (bool, error) {
	client := engine.HTTPClient{ArtifactRoot: r.Artifacts}
	actual, e := client.VerifyInputDigest(project, id, kind)
	if e != nil || actual != digest {
		return false, errors.New("input changed")
	}
	base := filepath.Join(r.Artifacts, "artifacts", id)
	raw, e := os.ReadFile(filepath.Join(base, "metadata.json"))
	if e != nil {
		return false, e
	}
	var meta struct {
		Filename  string
		MediaType string `json:"media_type"`
	}
	if json.Unmarshal(raw, &meta) != nil || !filepath.IsLocal(meta.Filename) || filepath.Base(meta.Filename) != meta.Filename {
		return false, errors.New("invalid input metadata")
	}
	if kind == "tela-video" && meta.MediaType != "video/mp4" {
		return false, errors.New("expected MP4 input")
	}
	ext := ".png"
	if meta.MediaType == "video/mp4" {
		ext = ".mp4"
	}
	dest := filepath.Join(dir, field+ext)
	src, e := os.Open(filepath.Join(base, meta.Filename))
	if e != nil {
		return false, e
	}
	defer src.Close()
	out, e := os.OpenFile(dest, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if e != nil {
		return false, e
	}
	h := sha256.New()
	_, e = io.Copy(io.MultiWriter(out, h), io.LimitReader(src, 1<<30+1))
	closeErr := out.Close()
	if e != nil || closeErr != nil || fmt.Sprintf("%x", h.Sum(nil)) != actual {
		return false, errors.New("failed to stage input")
	}
	return ext == ".png", nil
}

func (r Renderer) Run(ctx context.Context, body map[string]any) (res Result, err error) {
	start := time.Now()
	res.Execution = map[string]any{"windows": nil, "fallback": nil}
	defer func() { res.Execution["elapsed_ms"] = time.Since(start).Milliseconds() }()
	inv, e := tela.Read(r.Inventory)
	if e != nil {
		return res, e
	}
	a := maps.Clone(body)
	for _, k := range []string{"idempotency_key", "input_sha256", "frames", "weights", "recipe", "dataset", "rightsRef"} {
		delete(a, k)
	}
	a["revision"] = inv.Revision()
	params, _, e := tela.Validate(inv, a)
	if e != nil {
		return res, e
	}
	for _, k := range []string{"weights", "recipe", "dataset", "rightsRef", "frames"} {
		got, _ := json.Marshal(body[k])
		want, _ := json.Marshal(params[k])
		if string(got) != string(want) {
			return res, fmt.Errorf("changed %s", k)
		}
	}
	digests, _ := body["input_sha256"].(map[string]any)
	if e = tela.VerifyExample(params, digests); e != nil {
		return res, e
	}
	weights, _ := params["weights"].(map[string]string)
	if e = tela.VerifyModels(ctx, os.Getenv("TELA_MODELS"), weights); e != nil {
		res.Execution["failure"] = "MODEL_DIGEST_MISMATCH"
		return res, e
	}
	dir, e := os.MkdirTemp(r.Work, "tela-")
	if e != nil {
		return res, e
	}
	// The task volume is ephemeral. Keep the completed file available until
	// the control plane verifies the digest and retires this pod.
	maskPNG := false
	project, _ := body["project_id"].(string)
	for k, kind := range map[string]string{"source": "tela-video", "first": "image", "last": "image", "mask": "tela-mask", "reference": "image"} {
		if id, ok := params[k].(string); ok {
			digest, _ := digests[k].(string)
			png, e := r.stage(dir, project, id, k, kind, digest)
			if e != nil {
				return res, e
			}
			if k == "mask" {
				maskPNG = png
			}
		}
	}
	sourceFrames := 0
	if params["source"] != nil {
		var src map[string]any
		src, sourceFrames, e = probe(ctx, filepath.Join(dir, "source.mp4"))
		if e != nil {
			return res, e
		}
		res.Execution["source"] = src
		if params["mode"] == "Extend" {
			audio, _ := src["audio_streams"].([]map[string]any)
			if err := tela.ValidateExtend(sourceFrames, len(audio) > 0); err != nil {
				return res, err
			}
		}
		if params["example"] == "crush" && sourceFrames != 73 {
			return res, errors.New("unexpected source length")
		}
	}
	if e = os.WriteFile(filepath.Join(dir, "prompt.txt"), []byte(params["prompt"].(string)), 0600); e != nil {
		return res, e
	}
	args, e := tela.RenderArgs(params, maskPNG, sourceFrames)
	if e != nil {
		return res, e
	}
	res.Execution["arguments"] = args
	cmd := exec.CommandContext(ctx, "tela", args...)
	cmd.Dir = dir
	var evidence windowEvidence
	cmd.Stdout, cmd.Stderr = &evidence, &evidence
	err = cmd.Run()
	res.Execution["windows"] = evidence.observed()
	if cmd.ProcessState != nil {
		res.Execution["exit_code"] = cmd.ProcessState.ExitCode()
		res.Execution["cpu_ms"] = (cmd.ProcessState.SystemTime() + cmd.ProcessState.UserTime()).Milliseconds()
	}
	if err != nil {
		return res, err
	}
	res.Path = filepath.Join(dir, "output.mp4")
	decoded, _, e := probe(ctx, res.Path)
	if e != nil {
		return res, e
	}
	res.Execution["decoded"] = decoded
	res.Digest, err = checksum(res.Path)
	return res, err
}
