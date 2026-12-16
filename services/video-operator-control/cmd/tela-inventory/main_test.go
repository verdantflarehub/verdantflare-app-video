package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestWeightDigest(t *testing.T) {
	path := filepath.Join(t.TempDir(), "weight")
	if _, err := inspect(path); err == nil {
		t.Fatal("missing file")
	}
	if err := os.WriteFile(path, []byte("abc"), 0600); err != nil {
		t.Fatal(err)
	}
	m, err := inspect(path)
	if err != nil || !m.Available || m.SHA256 != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
		t.Fatal(m, err)
	}
	if m, err = inspect(""); err != nil || m.Available {
		t.Fatal("undeclared model")
	}
}
