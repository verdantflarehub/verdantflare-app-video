// Command studio-export writes (or verifies) the Market Chart studio/ bundle
// of an operator app from the exact bytes the control-plane image serves:
//
//	go run ./cmd/studio-export -charts ../../../verdantflare-market/charts            # write all three
//	go run ./cmd/studio-export -charts ../../../verdantflare-market/charts -check     # byte-compare, exit 1 on drift
//	go run ./cmd/studio-export -app video-lipsync -version 0.1.6 -out /tmp/studio     # one app, explicit dir
//
// dashboard-declaration.json and asset-index.json are served verbatim by
// /studio/dashboard-declaration.json and /studio/asset-index.json; Control
// pins their SHA-256 at release registration and Studio re-verifies on fetch.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/dashboard"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/operator"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

func main() {
	app := flag.String("app", "", "operator app id (default: all operator apps)")
	version := flag.String("version", "", "override Market appVersion (default: profile constant)")
	charts := flag.String("charts", "", "Market charts directory; bundle goes to <charts>/<appId>/studio")
	out := flag.String("out", "", "explicit studio/ output directory (requires -app)")
	check := flag.Bool("check", false, "verify existing files byte-for-byte instead of writing")
	flag.Parse()

	var targets []operator.Profile
	if *app != "" {
		p, ok := profiles.ByAppID(*app)
		if !ok {
			fatalf("unknown app %q", *app)
		}
		targets = []operator.Profile{p}
	} else {
		targets = profiles.All()
	}
	if *out != "" && len(targets) != 1 {
		fatalf("-out requires -app")
	}
	if *out == "" && *charts == "" {
		fatalf("one of -charts or -out is required")
	}
	drift := false
	for _, p := range targets {
		if *version != "" {
			p.AppVersion = *version
		}
		dir := *out
		if dir == "" {
			dir = filepath.Join(*charts, p.AppID, "studio")
		}
		bundle := dashboard.Bundle(p.Release())
		names := make([]string, 0, len(bundle))
		for n := range bundle {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, name := range names {
			want := bundle[name]
			path := filepath.Join(dir, name)
			if *check {
				got, err := os.ReadFile(path)
				status := "OK"
				if err != nil {
					status, drift = "MISSING", true
				} else if !bytes.Equal(got, want) {
					status, drift = "DRIFT", true
				}
				fmt.Printf("%-8s %s/%s sha256=%s\n", status, p.AppID, name, sum(want))
				continue
			}
			if err := os.MkdirAll(dir, 0o755); err != nil {
				fatalf("%v", err)
			}
			if err := os.WriteFile(path, want, 0o644); err != nil {
				fatalf("%v", err)
			}
			fmt.Printf("wrote    %s/%s sha256=%s\n", p.AppID, name, sum(want))
		}
		fmt.Printf("         %s %s artifactDigest=%s\n", p.AppID, p.AppVersion, "sha256:"+sum(bundle["asset-index.json"]))
	}
	if drift {
		os.Exit(1)
	}
}

func sum(raw []byte) string {
	s := sha256.Sum256(raw)
	return hex.EncodeToString(s[:])
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "studio-export: "+format+"\n", args...)
	os.Exit(2)
}
