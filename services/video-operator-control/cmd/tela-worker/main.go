package main

import (
	"context"
	"crypto/rand"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/lease"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/tela"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/telaworker"
	"log"
	"net/http"
	"os"
	"os/exec"
	"regexp"
	"strings"
	"time"
)

func required(key string) string {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		log.Fatal("missing ", key)
	}
	return v
}
func main() {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	raw, e := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader").Output()
	ids := strings.Fields(string(raw))
	if e != nil || len(ids) != 1 || !strings.HasPrefix(ids[0], "GPU-") {
		log.Fatal("expected one visible GPU")
	}
	d := tela.DeviceIdentity{Pod: required("POD_UID"), Container: required("CONTAINER_ID"), Boot: rand.Text(), GPU: ids[0]}
	r := telaworker.Renderer{Inventory: required("TELA_INVENTORY"), Artifacts: required("VIDEO_ARTIFACT_ROOT"), Work: required("TELA_WORK_DIR")}
	inv, e := tela.Read(r.Inventory)
	if e != nil {
		log.Fatal(e)
	}
	v, e := exec.CommandContext(ctx, "tela", "--version").CombinedOutput()
	if e != nil || regexp.MustCompile("[0-9]+[.][0-9]+[.][0-9]+").FindString(string(v)) != inv.Version {
		log.Fatal("Tela version mismatch")
	}
	if _, e := exec.LookPath("ffprobe"); e != nil {
		log.Fatal("ffprobe unavailable")
	}
	station := &lease.HTTPClient{BaseURL: required("STATION_RUNTIME_URL"), Holder: "tela", TokenPath: required("STATION_TOKEN_PATH")}
	worker := &telaworker.Server{Device: d, Token: required("TELA_WORKER_TOKEN"), Station: station, Run: r.Run}
	server := http.Server{Addr: ":8080", Handler: worker.Handler(), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 30 * time.Second}
	log.Fatal(server.ListenAndServe())
}
