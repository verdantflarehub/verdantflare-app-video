// Command h3-motion-control is the control plane of the H3 motion transfer operator.
package main

import (
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/app"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/cluster"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/engine"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

func main() {
	app.Run(profiles.MotionTransferProfile(), func(ws []engine.Workload) cluster.Planner { return profiles.SingleStagePlanner(ws[0]) })
}
