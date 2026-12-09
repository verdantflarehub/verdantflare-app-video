package app

import (
	"slices"
	"testing"
	"time"

	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/dashboard"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/mcpreg"
	"github.com/verdantflarehub/verdantflare-app-video/services/video-operator-control/internal/profiles"
)

// The etcd registration, tools/list and the Chart studio.mcp declaration must
// name the same tools on the same Service, or Studio's three-way intersection
// (installed fact x release declaration x runtime registration) drops them.
func TestRuntimeRegistrationMatchesReleaseDeclaration(t *testing.T) {
	for _, p := range profiles.All() {
		tools := RegistrationTools(p)
		reg, err := mcpreg.Build(p.AppID, "inst-1", dashboard.MCPEndpoint(p.Service()), p.AppVersion, tools, time.Now())
		if err != nil {
			t.Fatalf("%s: %v", p.AppID, err)
		}
		names := make([]string, 0, len(reg.Tools))
		for _, tool := range reg.Tools {
			names = append(names, tool.Name)
		}
		if !slices.Equal(names, p.Release().Tools) {
			t.Fatalf("%s: registered %v, declared %v", p.AppID, names, p.Release().Tools)
		}
		if reg.Key() != "/verdantflare/mcp/services/"+p.AppID || reg.Endpoint != "http://"+p.AppID+"-control.verdantflare-app.svc.cluster.local:8080/mcp" {
			t.Fatalf("%s: key %s endpoint %s", p.AppID, reg.Key(), reg.Endpoint)
		}
	}
}

func TestOpenLedgerFallsBackToMemoryWithoutDatabase(t *testing.T) {
	for _, k := range []string{"DATABASE_URL", "PGHOST", "PGUSER", "PGPASSWORD", "PGDATABASE", "PGSCHEMA"} {
		t.Setenv(k, "")
	}
	if _, ok := openLedger(t.Context(), "video-lipsync", "vls").(interface{ InFlight() int }); !ok {
		t.Fatal("ledger missing")
	}
}
