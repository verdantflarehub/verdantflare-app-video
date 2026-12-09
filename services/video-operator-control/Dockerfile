# One source tree, three operator control-plane images:
#   --build-arg CMD=video-engine-cluster-control | video-lipsync-control | h3-charswap-control
FROM golang:1.24-alpine AS build
ARG CMD=video-engine-cluster-control
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY cmd ./cmd
COPY internal ./internal
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/control ./cmd/${CMD}

FROM gcr.io/distroless/static:nonroot
COPY --from=build /out/control /control
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/control"]
