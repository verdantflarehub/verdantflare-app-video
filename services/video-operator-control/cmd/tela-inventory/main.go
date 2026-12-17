// Command tela-inventory runs on the worker host during model provisioning.
// Redirect stdout to a staging file and publish it atomically on success.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
)

func inspect(path string) (tela.Model, error) {
	if path == "" {
		return tela.Model{}, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return tela.Model{}, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
		return tela.Model{}, fmt.Errorf("empty or invalid weight")
	}
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil || n != info.Size() {
		return tela.Model{}, fmt.Errorf("incomplete weight read")
	}
	return tela.Model{Available: true, SHA256: hex.EncodeToString(h.Sum(nil))}, nil
}

func run() error {
	paths := map[string]*string{}
	for _, k := range []string{"fl2va_lora", "ref2va_lora", "fl2va", "ref2va", "text_encoder", "video_vae", "audio_vae"} {
		paths[k] = flag.String(k, "", "installed weight file")
	}
	device := flag.Int("device", 0, "NVIDIA device index")
	prompt := flag.String("crush-prompt", "", "official crush prompt file")
	rights := flag.String("rights-ref", "", "verified permission record ID")
	node := flag.String("node", os.Getenv("NODE_NAME"), "worker node name")
	flag.Parse()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	v, err := exec.CommandContext(ctx, "tela", "--version").CombinedOutput()
	if err != nil {
		return fmt.Errorf("tela version: %w", err)
	}
	ver := regexp.MustCompile("[0-9]+[.][0-9]+[.][0-9]+").Find(v)
	if len(ver) == 0 {
		return fmt.Errorf("unrecognized tela version")
	}
	gpu, err := exec.CommandContext(ctx, "nvidia-smi", "-i", fmt.Sprint(*device), "--query-gpu=name,driver_version,memory.free", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return fmt.Errorf("gpu probe: %w", err)
	}
	name, driver, ok := strings.Cut(strings.TrimSpace(string(gpu)), ",")
	driver, mem, hasMem := strings.Cut(driver, ",")
	free, err := strconv.Atoi(strings.TrimSpace(mem))
	if err != nil || free < 0 || !hasMem || !ok || name == "" || strings.TrimSpace(driver) == "" {
		return fmt.Errorf("invalid gpu probe")
	}
	inv := tela.Inventory{GPU: name, Driver: strings.TrimSpace(driver), Version: string(ver), Models: map[string]tela.Model{}}
	inv.Node = *node
	if inv.Node == "" {
		inv.Node, _ = os.Hostname()
	}
	inv.SampledAt = time.Now().UTC().Format(time.RFC3339)
	inv.FreeMiB = free
	if *prompt != "" {
		raw, e := os.ReadFile(*prompt)
		if e != nil {
			return e
		}
		if fmt.Sprintf("%x", sha256.Sum256(raw)) != tela.CrushPromptSHA {
			return fmt.Errorf("unexpected crush prompt digest")
		}
		inv.CrushPrompt = string(raw)
		inv.RightsRef = *rights
	}
	for k, p := range paths {
		if *p == "" && os.Getenv("TELA_MODELS") != "" {
			full := filepath.Join(os.Getenv("TELA_MODELS"), tela.ModelFiles[k])
			if _, statErr := os.Stat(full); !os.IsNotExist(statErr) {
				*p = full
			}
		}
		m, err := inspect(*p)
		if err != nil {
			return fmt.Errorf("%s: %w", k, err)
		}
		inv.Models[k] = m
	}
	return json.NewEncoder(os.Stdout).Encode(inv)
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
