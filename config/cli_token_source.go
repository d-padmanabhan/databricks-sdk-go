package config

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"time"

	"github.com/databricks/databricks-sdk-go/logger"
	"golang.org/x/oauth2"
)

// databricksCliMinSize distinguishes the new Go CLI (>= 0.100.0) from the
// legacy Python CLI by file size.
const databricksCliMinSize = 1024 * 1024

var (
	ErrCliNotFound       = errors.New("databricks CLI not found")
	ErrLegacyCliDetected = errors.New("legacy databricks CLI detected; upgrade to >= 0.100.0")
)

type cliTokenResponse struct {
	AccessToken string `json:"access_token"`
	TokenType   string `json:"token_type"`
	Expiry      string `json:"expiry"`
}

// cliCommand is a single CLI invocation with an associated warning message
// that is logged when this command fails and we fall back to the next one.
type cliCommand struct {
	args []string
	// usedFlags lists all flags passed in this command. When the CLI reports
	// "unknown flag: <flag>" for one of these, we fall back to the next command.
	usedFlags      []string
	warningMessage string
}

// CliTokenSource fetches OAuth tokens by shelling out to the Databricks CLI.
// It holds a list of commands ordered from most feature-rich to simplest,
// falling back progressively for older CLI versions that lack newer flags.
type CliTokenSource struct {
	commands []cliCommand
	// activeCommandIndex is the index of the CLI command known to work, or -1
	// if not yet resolved. Once resolved it never changes — older CLIs don't
	// gain new flags. We use atomic.Int32 instead of sync.Once because
	// probing must be retryable on transient errors: concurrent callers may
	// redundantly probe, but all converge to the same index.
	activeCommandIndex atomic.Int32
}

func NewCliTokenSource(cfg *Config) (*CliTokenSource, error) {
	cliPath, err := findDatabricksCli(cfg.DatabricksCliPath)
	if err != nil {
		return nil, err
	}
	commands := buildCliCommands(cliPath, cfg)
	if len(commands) == 0 {
		return nil, fmt.Errorf("cannot configure CLI token source: neither profile nor host is set")
	}
	ts := &CliTokenSource{commands: commands}
	ts.activeCommandIndex.Store(-1)
	return ts, nil
}

// buildCliCommands constructs the list of CLI commands for fetching an auth
// token, ordered from most feature-rich to simplest. The order defines the
// fallback chain: when a command fails with an unknown flag error, the next
// one is tried.
//
// When cfg.Profile is set, --force-refresh is based on the --profile command.
// When cfg.Profile is empty, --force-refresh is based on the --host command
// instead, so host-only configurations still benefit from cache bypass.
func buildCliCommands(cliPath string, cfg *Config) []cliCommand {
	var commands []cliCommand
	if cfg.Profile != "" {
		commands = append(commands, cliCommand{
			args:           []string{cliPath, "auth", "token", "--profile", cfg.Profile, "--force-refresh"},
			usedFlags:      []string{"--force-refresh", "--profile"},
			warningMessage: "Databricks CLI does not support --force-refresh flag. The CLI's token cache may provide stale tokens. Please upgrade your CLI to the latest version.",
		})
		commands = append(commands, cliCommand{
			args:           []string{cliPath, "auth", "token", "--profile", cfg.Profile},
			usedFlags:      []string{"--profile"},
			warningMessage: "Databricks CLI does not support --profile flag. Falling back to --host. Please upgrade your CLI to the latest version.",
		})
	}
	if cfg.Host != "" {
		hostArgs := []string{cliPath, "auth", "token", "--host", cfg.Host}
		switch cfg.HostType() {
		case AccountHost:
			hostArgs = append(hostArgs, "--account-id", cfg.AccountID)
		}
		if cfg.Profile == "" {
			forceArgs := append(hostArgs[:len(hostArgs):len(hostArgs)], "--force-refresh")
			commands = append(commands, cliCommand{
				args:           forceArgs,
				usedFlags:      []string{"--force-refresh"},
				warningMessage: "Databricks CLI does not support --force-refresh flag. The CLI's token cache may provide stale tokens. Please upgrade your CLI to the latest version.",
			})
		}
		commands = append(commands, cliCommand{args: hostArgs})
	}
	return commands
}

// Token fetches an OAuth token by shelling out to the Databricks CLI.
func (c *CliTokenSource) Token(ctx context.Context) (*oauth2.Token, error) {
	// If the working command has already been identified, call it directly.
	// Otherwise, probe each command in order to find one that works.
	if idx := int(c.activeCommandIndex.Load()); idx >= 0 {
		return c.execCliCommand(ctx, c.commands[idx].args)
	}
	return c.probeAndExec(ctx)
}

// probeAndExec walks the command list from most-featured to simplest, looking
// for a CLI command that succeeds. When a command fails with "unknown flag" for
// one of its [cliCommand.usedFlags], it logs a warning and tries the next. Any
// other error stops probing immediately and is returned to the caller.
// On success, [activeCommandIndex] is stored so future calls skip probing.
func (c *CliTokenSource) probeAndExec(ctx context.Context) (*oauth2.Token, error) {
	for i := range c.commands {
		cmd := c.commands[i]
		tok, err := c.execCliCommand(ctx, cmd.args)
		if err == nil {
			c.activeCommandIndex.Store(int32(i))
			return tok, nil
		}
		lastCommand := i == len(c.commands)-1
		if lastCommand || !isUnknownFlagError(err, cmd.usedFlags) {
			return nil, err
		}
		logger.Warnf(ctx, cmd.warningMessage)
	}
	return nil, fmt.Errorf("cannot get access token: no CLI commands configured")
}

func (c *CliTokenSource) execCliCommand(ctx context.Context, args []string) (*oauth2.Token, error) {
	cmd := exec.CommandContext(ctx, args[0], args[1:]...)
	stdout, err := cmd.Output()
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			// Format with %q: the CLI's stderr can be multi-line (includes usage
			// text on unknown-flag errors) and quoting keeps it on one line so
			// log aggregators don't split a single error across multiple entries.
			// We intentionally discard exec.ExitError — the stderr text is the
			// CLI's error contract; exit codes and process state are not useful.
			return nil, fmt.Errorf("cannot get access token: %q",
				strings.TrimSpace(string(exitErr.Stderr)))
		}
		return nil, fmt.Errorf("cannot get access token: %w", err)
	}
	var resp cliTokenResponse
	if err := json.Unmarshal(stdout, &resp); err != nil {
		return nil, fmt.Errorf("cannot parse CLI response: %w", err)
	}
	expiry, err := parseExpiry(resp.Expiry)
	if err != nil {
		return nil, fmt.Errorf("cannot parse token expiry: %w", err)
	}
	return &oauth2.Token{
		AccessToken: resp.AccessToken,
		TokenType:   resp.TokenType,
		Expiry:      expiry,
	}, nil
}

// isUnknownFlagError returns true if the error message indicates the CLI does
// not recognize one of the given flags.
func isUnknownFlagError(err error, flags []string) bool {
	msg := err.Error()
	for _, flag := range flags {
		if strings.Contains(msg, "unknown flag: "+flag) {
			return true
		}
	}
	return false
}

// parseExpiry parses an expiry time string in multiple formats for cross-SDK compatibility.
//
// Supported formats:
//  1. RFC 3339 with nanoseconds (e.g., "2024-03-20T10:30:00.123456789Z")
//  2. RFC 3339 (e.g., "2024-03-20T10:30:00Z" or "2024-03-20T10:30:00+01:00")
//  3. Space-separated without fractional seconds (e.g., "2024-03-20 10:30:00")
//  4. Space-separated with fractional seconds (e.g., "2024-03-20 10:30:00.123")
//
// The Databricks CLI outputs time.RFC3339Nano format.
//
// Formats 3 and 4 are supported for parity with the Python and Java SDKs, which accept
// space-separated datetime formats and assume the local timezone.
func parseExpiry(expiry string) (time.Time, error) {
	if t, err := time.Parse(time.RFC3339Nano, expiry); err == nil {
		return t, nil
	}
	if t, err := time.Parse(time.RFC3339, expiry); err == nil {
		return t, nil
	}

	if t, err := time.Parse("2006-01-02 15:04:05", expiry); err == nil {
		return t, nil
	}

	layouts := []string{
		"2006-01-02 15:04:05.9",
		"2006-01-02 15:04:05.99",
		"2006-01-02 15:04:05.999",
		"2006-01-02 15:04:05.9999",
		"2006-01-02 15:04:05.99999",
		"2006-01-02 15:04:05.999999",
		"2006-01-02 15:04:05.9999999",
		"2006-01-02 15:04:05.99999999",
		"2006-01-02 15:04:05.999999999",
	}
	for _, layout := range layouts {
		if t, err := time.Parse(layout, expiry); err == nil {
			return t, nil
		}
	}

	return time.Time{}, fmt.Errorf("cannot parse expiry %q", expiry)
}

func findDatabricksCli(cliPath string) (string, error) {
	if cliPath == "" {
		path, err := findInPath("databricks")
		if err != nil && runtime.GOOS == "windows" {
			return findInPath("databricks.exe")
		}
		return path, err
	}
	if strings.Contains(cliPath, string(filepath.Separator)) || strings.Contains(cliPath, "/") {
		return validateCliPath(cliPath)
	}
	return findInPath(cliPath)
}

func findInPath(name string) (string, error) {
	pathEnv := os.Getenv("PATH")
	if pathEnv == "" {
		return "", ErrCliNotFound
	}
	lastErr := ErrCliNotFound
	for _, dir := range filepath.SplitList(pathEnv) {
		validPath, err := validateCliPath(filepath.Join(dir, name))
		if err == nil {
			return validPath, nil
		}
		if errors.Is(err, ErrLegacyCliDetected) {
			lastErr = err
		}
	}
	return "", lastErr
}

func validateCliPath(path string) (string, error) {
	info, err := os.Stat(path)
	if os.IsNotExist(err) || (err == nil && info.IsDir()) {
		return "", ErrCliNotFound
	}
	if err != nil {
		return "", fmt.Errorf("cannot stat CLI path: %w", err)
	}
	if info.Size() < databricksCliMinSize {
		return "", ErrLegacyCliDetected
	}
	return path, nil
}
