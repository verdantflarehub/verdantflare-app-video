package main

import (
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/app"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/cluster"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
	"os"
)

func main() {
	app.Run(profiles.TelaProfile(os.Getenv("TELA_INVENTORY")), func(ws []engine.Workload) cluster.Planner { return profiles.SingleStagePlanner(ws[0]) })
}
