package profiles

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The control planes hold zero Kubernetes RBAC: no K8s Lease, no deployments/scale.
func TestControlPlaneHasNoDirectKubernetesCalls(t *testing.T) {
	banned := []string{"deployments/" + "scale", "coordination." + "k8s.io", "gpu-task-" + "h3", "kubernetes." + "default.svc", "serviceaccount/" + "token"}
	err := filepath.WalkDir("../..", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "no_k8s_test.go") {
			return err
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		for _, b := range banned {
			if strings.Contains(string(raw), b) {
				t.Errorf("%s references %q", p, b)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}
