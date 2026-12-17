// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Gate tests for engine-manager's LAN HTTP surfaces: the model list
// (/v1/models) and the per-engine capacity document (/v1/engine-state). Both
// are cluster data: a LAN caller must be a pinned cluster peer, while this
// node's own scanner keeps reading them over loopback in plaintext in every
// membership state (that is what makes a standalone machine still show its own
// models and its own engines). Every route serveHTTP registers comes from
// gatedSurfaces in httpserver.go; the canned checks below walk that list's
// paths, and TestGatedSurface_KeepsEveryRegisteredRouteBehindBothGates drives
// the muxes themselves.
package main

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"encoding/pem"
	"math/big"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/clustertrust"
)

// mintLeaf returns a self-signed Ed25519 leaf carrying uuid in its CN and its
// urn:nvpair:node: URI SAN, matching what nvpair-cluster-manager issues.
func mintLeaf(t *testing.T, uuid string) (certPEM, keyPEM []byte) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	require.NoError(t, err, "genkey")
	serial, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 128))
	require.NoError(t, err)
	san, err := url.Parse("urn:nvpair:node:" + uuid)
	require.NoError(t, err)
	tmpl := &x509.Certificate{
		SerialNumber:          serial,
		Subject:               pkix.Name{CommonName: uuid},
		URIs:                  []*url.URL{san},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().AddDate(1, 0, 0),
		KeyUsage:              x509.KeyUsageDigitalSignature,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
		BasicConstraintsValid: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, pub, priv)
	require.NoError(t, err, "create cert")
	keyDER, err := x509.MarshalPKCS8PrivateKey(priv)
	require.NoError(t, err)
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
		pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER})
}

// clusterDirFor writes a cluster dir holding this node's identity, an active
// admission, and a pin for each peer uuid -> cert PEM.
func clusterDirFor(t *testing.T, certPEM, keyPEM []byte, pins map[string][]byte) string {
	t.Helper()
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "node.crt"), certPEM, 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "node.key"), keyPEM, 0o600))
	admission, err := json.Marshal(map[string]any{"counter": 1, "activated": 1, "clusterId": "gate-test", "epoch": 1})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "admission.json"), admission, 0o600))
	trusted := filepath.Join(dir, "trusted")
	require.NoError(t, os.MkdirAll(trusted, 0o700))
	for uuid, cert := range pins {
		body, err := json.Marshal(map[string]string{"nodeUuid": uuid, "certPem": string(cert)})
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(filepath.Join(trusted, uuid+".json"), body, 0o600))
	}
	return dir
}

func writeTestResponse(t *testing.T, w http.ResponseWriter, body []byte) {
	t.Helper()
	_, err := w.Write(body)
	assert.NoError(t, err)
}

func okHandler(t *testing.T) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeTestResponse(t, w, []byte(`{"models":["llama"]}`))
	})
}

// The two checks below take a path so they can be run for every route in
// gatedSurfaces, but note what that walk does and does not prove: each check
// wraps a canned okHandler and never touches a mux, so it proves the gate itself
// refuses the right callers at that path, not that the route was registered
// behind the gate. TestGatedSurface_KeepsEveryRegisteredRouteBehindBothGates
// drives the real muxes for that second half.

// requirePlaintextServesOnlyLoopback is the plaintext personality's contract for
// one route: this node's own scanner is served, every other caller is refused.
func requirePlaintextServesOnlyLoopback(t *testing.T, path string) {
	t.Helper()
	h := loopbackOnly(okHandler(t))

	test := func(name, remote string, wantStatus int) {
		t.Run(name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodGet, path, nil)
			req.RemoteAddr = remote
			h(rec, req)
			require.Equal(t, wantStatus, rec.Code)
		})
	}
	test("IPv4 loopback", "127.0.0.1:51234", http.StatusOK)
	test("IPv6 loopback", "[::1]:51234", http.StatusOK)
	test("private LAN", "192.168.1.42:51234", http.StatusForbidden)
	test("private network", "10.0.0.7:51234", http.StatusForbidden)
}

// requirePinnedPeerForEveryClusterRequest is the mTLS personality's contract for
// one route: a pinned peer answers and nobody else does — including while this
// node belongs to no cluster, where it must admit no one at all rather than fall
// open.
func requirePinnedPeerForEveryClusterRequest(t *testing.T, path string) {
	t.Helper()
	selfCert, selfKey := mintLeaf(t, "eecada3c-6537-4b68-8c80-aee75d11c54b")
	peerCert, peerKey := mintLeaf(t, "5088aeab-21ea-4eec-8df5-75e2f4fa017b")
	strangerCert, strangerKey := mintLeaf(t, "1c0af0fb-8de0-413e-8301-501b7d18d9c9")

	// self pins peer only. peer and stranger both pin self, so both can complete a
	// handshake to self — the asymmetry that proves the pin gate does the work.
	selfMesh := clustertrust.Open(clusterDirFor(t, selfCert, selfKey, map[string][]byte{"5088aeab-21ea-4eec-8df5-75e2f4fa017b": peerCert}))
	peerMesh := clustertrust.Open(clusterDirFor(t, peerCert, peerKey, map[string][]byte{"eecada3c-6537-4b68-8c80-aee75d11c54b": selfCert}))
	strangerMesh := clustertrust.Open(clusterDirFor(t, strangerCert, strangerKey, map[string][]byte{"eecada3c-6537-4b68-8c80-aee75d11c54b": selfCert}))

	srv := httptest.NewUnstartedServer(requirePinnedPeer(selfMesh, okHandler(t)))
	srv.TLS = selfMesh.ServerTLSConfig()
	srv.StartTLS()
	defer srv.Close()

	get := func(m *clustertrust.Mesh) (int, error) {
		cfg, ok := m.ClientTLSConfig("eecada3c-6537-4b68-8c80-aee75d11c54b")
		require.True(t, ok, "a mesh pinning eecada3c-6537-4b68-8c80-aee75d11c54b must build a client for it")
		client := &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{TLSClientConfig: cfg}}
		resp, err := client.Get(srv.URL + path)
		if err != nil {
			return 0, err
		}
		defer resp.Body.Close()
		return resp.StatusCode, nil
	}

	code, err := get(peerMesh)
	require.NoError(t, err, "pinned peer: code (%v, %v)", code, err)
	require.Equal(t, http.StatusOK, code, "pinned peer")
	code, err = get(strangerMesh)
	require.NoError(t, err, "unpinned cluster identity: code (%v, %v)", code, err)
	require.Equal(t, http.StatusForbidden, code, "unpinned cluster identity")

	// An unauthenticated request never carries a client cert, so it is refused
	// whatever this node's membership is — the gate has no membership branch.
	test := func(name string, clustered bool) {
		t.Run(name, func(t *testing.T) {
			mesh := selfMesh
			if !clustered {
				mesh = clustertrust.Open(t.TempDir())
			}
			rec := httptest.NewRecorder()
			requirePinnedPeer(mesh, okHandler(t))(rec, httptest.NewRequest(http.MethodGet, path, nil))
			require.Equal(t, http.StatusForbidden, rec.Code)
		})
	}
	test("clustered", true)
	test("unclustered", false)
}

// TestModelSurface_RestrictsPlaintextToLoopback: the plaintext personality serves
// this node's own scanner and nothing else. It must keep working while
// unclustered — a standalone machine reads its own inventory this way — and must
// refuse a LAN caller, which is the leak this gate closes. It runs for every
// gated route so the gate's contract is checked at each path; that the routes are
// actually behind the gate is
// TestGatedSurface_KeepsEveryRegisteredRouteBehindBothGates' job.
func TestModelSurface_RestrictsPlaintextToLoopback(t *testing.T) {
	for _, path := range gatedSurfacePaths() {
		t.Run("path "+path, func(t *testing.T) {
			requirePlaintextServesOnlyLoopback(t, path)
		})
	}
}

// TestCapacitySurface_RestrictsPlaintextToLoopback: a node's per-engine slot,
// queue and context figures are its own, so the capacity route takes the same
// plaintext gate as the model list — this node's scanner over loopback, no LAN
// caller in cleartext.
func TestCapacitySurface_RestrictsPlaintextToLoopback(t *testing.T) {
	requirePlaintextServesOnlyLoopback(t, engineCapacityPath)
}

// TestModelSurface_RequiresPinnedPeerForEveryClusterRequest: the mTLS personality
// admits a pinned
// cluster peer and nobody else — including while this node belongs to no cluster,
// where it must admit no one at all rather than falling open.
func TestModelSurface_RequiresPinnedPeerForEveryClusterRequest(t *testing.T) {
	for _, path := range gatedSurfacePaths() {
		t.Run("path "+path, func(t *testing.T) {
			requirePinnedPeerForEveryClusterRequest(t, path)
		})
	}
}

// TestCapacitySurface_RequiresPinnedPeerForEveryClusterRequest: capacity is
// cluster data of the same kind the model list is — per-engine slot ceilings and
// what this host is running — so a peer reaches it only over cluster mTLS with
// a certificate this node pins.
func TestCapacitySurface_RequiresPinnedPeerForEveryClusterRequest(t *testing.T) {
	requirePinnedPeerForEveryClusterRequest(t, engineCapacityPath)
}

// TestGatedSurface_KeepsEveryRegisteredRouteBehindBothGates drives the muxes
// serveHTTP actually serves, rather than a gate wrapped around a canned handler.
// The canned checks above cannot fail for an unregistered or ungated path; this
// one can: a route reaching either mux without its gate answers something other
// than the gate's refusal. What the loopback and pinned-peer cases assert is only
// that the gate did not refuse, since the real handlers answer 200 or 503
// depending on cached state that is not this test's subject.
func TestGatedSurface_KeepsEveryRegisteredRouteBehindBothGates(t *testing.T) {
	exec := newTestExecutor(t, testEngineManifest(filepath.Join(t.TempDir(), "missing"+exeExt())))
	unclustered := clustertrust.Open(t.TempDir())
	plain, cluster := gatedMuxes(exec, unclustered)

	serve := func(h http.Handler, path, remote string) (int, string) {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, path, nil)
		req.RemoteAddr = remote
		h.ServeHTTP(rec, req)
		return rec.Code, rec.Body.String()
	}

	for _, path := range gatedSurfacePaths() {
		t.Run("plaintext "+path, func(t *testing.T) {
			code, body := serve(plain, path, "192.168.1.42:51234")
			require.Equal(t, http.StatusForbidden, code,
				"a LAN caller reached %s in cleartext: it is not behind loopbackOnly (body %q)", path, body)
			require.Contains(t, body, "plaintext")

			code, _ = serve(plain, path, "127.0.0.1:51234")
			require.NotEqual(t, http.StatusForbidden, code,
				"this node's own scanner was refused at %s", path)
		})

		// No client certificate at all, against this node's unclustered mesh
		// (meshes above): the unauthenticated caller must meet the pin gate on
		// every route. The gate has no membership branch (httpserver.go's
		// requirePinnedCaller), and the clustered state of the same request is
		// covered by requirePinnedPeerForEveryClusterRequest's "unclustered"
		// and "clustered" subtests above.
		t.Run("cluster "+path, func(t *testing.T) {
			code, body := serve(cluster, path, "127.0.0.1:51234")
			require.Equal(t, http.StatusForbidden, code,
				"an unauthenticated caller reached %s: it is not behind requirePinnedPeer (body %q)", path, body)
			require.Contains(t, body, "pinned cluster peer")
		})
	}
}
