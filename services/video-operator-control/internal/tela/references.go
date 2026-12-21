package tela

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

type Reference struct {
	Role, Kind, Label, Tag, Suffix string
	Limit                          int
}

var References = []Reference{
	{"reference", "image", "图像", "Picture", ".png:0.92mp", 8},
	{"source", "tela-video", "视频", "Video", ".mp4", 16},
	{"audio", "tela-audio", "音频", "Audio", ".wav", 16},
}

func (r Reference) Key(n int) string {
	if n == 1 {
		return r.Role
	}
	return r.Role + "_" + strconv.Itoa(n)
}
func InputKinds() map[string]string {
	kinds := map[string]string{"first": "image", "last": "image", "mask": "tela-mask"}
	for _, r := range References {
		for i := 1; i <= r.Limit; i++ {
			kinds[r.Key(i)] = r.Kind
		}
	}
	return kinds
}

var mention = regexp.MustCompile("@(图像|视频|音频)([0-9]+)")

func EnginePrompt(p map[string]any) (string, error) {
	prompt, _ := p["prompt"].(string)
	if p["mode"] != "REF2VA" {
		return prompt, nil
	}
	invalid := strings.Contains(prompt, "@失效")
	text := mention.ReplaceAllStringFunc(prompt, func(token string) string {
		match := mention.FindStringSubmatch(token)
		n, err := strconv.Atoi(match[2])
		for _, r := range References {
			if r.Label == match[1] && err == nil && n >= 1 && n <= r.Limit && p[r.Key(n)] != nil {
				return fmt.Sprintf("<%s %d>", r.Tag, n)
			}
		}
		invalid = true
		return token
	})
	if invalid {
		return "", fmt.Errorf("invalid reference in prompt")
	}
	return text, nil
}
