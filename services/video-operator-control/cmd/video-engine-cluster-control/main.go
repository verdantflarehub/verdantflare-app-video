// Command video-engine-cluster-control is the control plane of the
// video-engine-cluster operator (FastH3, Regenerate 2K, Singularity, RIFE, Depth).
package main

import (
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/app"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

func main() { app.Run(profiles.EngineClusterProfile(), profiles.EngineClusterPlanner) }
