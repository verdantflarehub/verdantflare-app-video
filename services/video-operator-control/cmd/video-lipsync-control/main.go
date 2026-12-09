// Command video-lipsync-control is the control plane of the video-lipsync operator.
package main

import (
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/app"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/cluster"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

func main() {
	app.Run(profiles.LipSyncProfile(), func(ws []engine.Workload) cluster.Planner { return profiles.SingleStagePlanner(ws[0]) })
}
