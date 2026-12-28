package engine

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

var projectArtifactID = regexp.MustCompile("^art_[0-9a-f]{32}$")

// VerifyInput reads the immutable ArtifactStore record and verifies its content
// before a motion job can be admitted to the GPU queue.
func (c *HTTPClient) VerifyInput(project, id, kind string) error {
	_, err := c.VerifyInputDigest(project, id, kind)
	return err
}

func (c *HTTPClient) VerifyInputDigest(project, id, kind string) (string, error) {
	return c.verifyDigest(project, id, kind, nativeInput)
}

const stationCache = "tela.station_input"

type inputScope int

const (
	nativeInput inputScope = iota
	fixedInput
	admittedTelaInput // The worker rechecks the digest pinned at admission for either source.
)

func (c *HTTPClient) VerifyTelaCache(project, id, kind string) (string, error) {
	return c.verifyDigest(project, id, kind, fixedInput)
}

// VerifyAdmittedTelaInput rechecks a pinned worker input, never admitting a new one.
func (c *HTTPClient) VerifyAdmittedTelaInput(project, id, kind, expected string) error {
	actual, err := c.verifyDigest(project, id, kind, admittedTelaInput)
	if err != nil {
		return err
	}
	if actual != expected {
		return errors.New("input changed")
	}
	return nil
}

func (c *HTTPClient) verifyDigest(project, id, kind string, scope inputScope) (string, error) {
	missing := errors.New("NOT_FOUND: input artifact unavailable in this project")
	invalid := errors.New("INVALID_ARGUMENT: inconsistent input artifact")
	if !projectArtifactID.MatchString(id) {
		return "", errors.New("INVALID_ARGUMENT: invalid artifact ID")
	}
	dir := filepath.Join(c.artifactRoot(), "artifacts", id)
	info, err := os.Lstat(dir)
	if err != nil || !info.IsDir() {
		return "", missing
	}
	metaPath := filepath.Join(dir, "metadata.json")
	info, err = os.Lstat(metaPath)
	if err != nil || !info.Mode().IsRegular() || info.Size() > 65536 {
		return "", missing
	}
	raw, err := os.ReadFile(metaPath)
	if err != nil {
		return "", missing
	}
	var meta artifactMetadata
	if json.Unmarshal(raw, &meta) != nil || meta.ArtifactID != id || meta.ProjectID != project || (scope != admittedTelaInput && (meta.Operation == stationCache) != (scope == fixedInput)) {
		return "", missing
	}
	validType := strings.HasPrefix(meta.MediaType, kind+"/")
	if kind == "tela-video" {
		validType = meta.MediaType == "video/mp4"
	}
	if kind == "tela-audio" {
		validType = meta.MediaType == "audio/wav"
	}
	if kind == "tela-mask" {
		validType = meta.MediaType == "image/png" || meta.MediaType == "video/mp4"
	}
	if !validType || !filepath.IsLocal(meta.Filename) || filepath.Base(meta.Filename) != meta.Filename || meta.Filename == "metadata.json" || meta.Size <= 0 || meta.Size > 1<<30 {
		return "", invalid
	}
	path := filepath.Join(dir, meta.Filename)
	info, err = os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() != int64(meta.Size) {
		return "", invalid
	}
	f, err := os.Open(path)
	if err != nil {
		return "", missing
	}
	defer f.Close()
	digest := sha256.New()
	n, err := io.Copy(digest, io.LimitReader(f, int64(meta.Size)+1))
	if err != nil || n != int64(meta.Size) || hex.EncodeToString(digest.Sum(nil)) != meta.SHA256 {
		return "", invalid
	}
	return meta.SHA256, nil
}
