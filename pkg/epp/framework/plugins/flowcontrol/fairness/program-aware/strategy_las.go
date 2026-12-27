/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package programaware

import (
	"math"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// Output tokens are weighted ~2x input tokens to reflect their relative cost.
const (
	weightInputToken  = 1
	weightOutputToken = 2
)

// priorOutputTokens is the output estimate for a program with no completed request.
const priorOutputTokens = 500

// estimateAttributeKey is the per-request attribute under which OnPreRequest stores the cost it
// charged, for OnCompleted to settle. Each plugin instance scopes it to its own name, because every
// instance charges and settles the same request.
var estimateAttributeKey = plugin.NewDataKey("las-estimate", ProgramAwarePluginType)

type lasState struct {
	mu              sync.Mutex
	attainedService float64
	// decayAnchor marks the instant up to which time-based decay has been folded into
	// attainedService. Decay is applied lazily by Service and AddService, so an idle program's
	// service ages out in wall-clock time without the program ever being visited by Pick, and it
	// accrues continuously, including while requests are in flight.
	decayAnchor time.Time

	// Completed output tokens, for the estimate charged at dispatch.
	outputSum   float64
	outputCount int
}

// decayLocked folds in the decay accrued since decayAnchor and advances the anchor to now.
// halfLifeSeconds of 0 disables decay. The caller must hold mu.
func (s *lasState) decayLocked(now time.Time, halfLifeSeconds float64) {
	if s.decayAnchor.IsZero() {
		s.decayAnchor = now
		return
	}
	elapsed := now.Sub(s.decayAnchor).Seconds()
	if elapsed <= 0 {
		return
	}
	if halfLifeSeconds > 0 {
		s.attainedService *= math.Exp2(-elapsed / halfLifeSeconds)
	}
	s.decayAnchor = now
}

// Service returns the attained service with decay up to now applied. Folding the decay in writes
// the decayed value back and advances the anchor, so Service mutates lasState.
func (s *lasState) Service(now time.Time, halfLifeSeconds float64) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.decayLocked(now, halfLifeSeconds)
	return s.attainedService
}

// AddService folds in pending decay, then accumulates cost, and returns the new total.
func (s *lasState) AddService(cost float64, now time.Time, halfLifeSeconds float64) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.decayLocked(now, halfLifeSeconds)
	s.attainedService = max(s.attainedService+cost, 0)
	return s.attainedService
}

func (s *lasState) recordOutput(tokens int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.outputSum += float64(tokens)
	s.outputCount++
}

func (s *lasState) meanOutput() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.outputCount == 0 {
		return priorOutputTokens
	}
	return s.outputSum / float64(s.outputCount)
}

// lasEstimate is the cost OnPreRequest charged for a request, and when.
type lasEstimate struct {
	cost      float64
	chargedAt time.Time
}

// remaining returns what is left of the estimate in the attained service at now, after decay.
// halfLifeSeconds of 0 disables decay.
func (e lasEstimate) remaining(now time.Time, halfLifeSeconds float64) float64 {
	elapsed := now.Sub(e.chargedAt).Seconds()
	if halfLifeSeconds <= 0 || elapsed <= 0 {
		return e.cost
	}
	return e.cost * math.Exp2(-elapsed/halfLifeSeconds)
}

func newAttainedServiceCollector(labels prometheus.Labels) *prometheus.GaugeVec {
	return prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem:   eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:        "program_aware_attained_service_tokens",
			Help:        metricsutil.HelpMsgWithStability("Time-decayed attained service (weighted tokens consumed) per program.", compbasemetrics.ALPHA),
			ConstLabels: labels,
		},
		[]string{"program_id"},
	)
}

var _ Strategy = &LASStrategy{}

type LASStrategy struct {
	weightService         float64
	weightHeadWait        float64
	halfLifeSeconds       float64
	attainedServiceTokens *prometheus.GaugeVec

	// chargeEstimateAtDispatch charges an estimated cost at PreRequest and settles it at completion.
	chargeEstimateAtDispatch bool
	estimateKey              plugin.DataKey

	state sync.Map // key: program ID (string), value: *lasState
}

func (s *LASStrategy) getOrCreateState(id string) *lasState {
	if a, ok := s.state.Load(id); ok {
		if st, ok := a.(*lasState); ok {
			return st
		}
	}
	fresh := &lasState{}
	actual, _ := s.state.LoadOrStore(id, fresh)
	if st, ok := actual.(*lasState); ok {
		return st
	}
	s.state.Store(id, fresh)
	return fresh
}

func (s *LASStrategy) Name() string { return "las" }

func (s *LASStrategy) Pick(_ int, queues map[string]QueueInfo) flowcontrol.FlowQueueAccessor {
	type entry struct {
		service    float64
		headWaitMs float64
	}

	entries := make(map[string]entry)
	minService, maxService := 0.0, 0.0
	minWait, maxWait := 0.0, 0.0
	first := true
	now := time.Now()

	for id, qi := range queues {
		// Empty entries can appear transiently (a queue drained between iteration and scoring); they
		// carry nothing to score, and skipping them before getOrCreateState avoids resurrecting state
		// for a program the eviction sweep is concurrently removing.
		if qi.Metrics == nil || qi.Len == 0 {
			continue
		}

		service := s.getOrCreateState(id).Service(now, s.halfLifeSeconds)
		var headWaitMs float64
		if head := qi.Queue.Peek(); head != nil {
			headWaitMs = float64(time.Since(head.EnqueueTime()).Milliseconds())
		}

		entries[id] = entry{service: service, headWaitMs: headWaitMs}

		if first {
			minService, maxService = service, service
			minWait, maxWait = headWaitMs, headWaitMs
			first = false
		} else {
			minService = min(minService, service)
			maxService = max(maxService, service)
			minWait = min(minWait, headWaitMs)
			maxWait = max(maxWait, headWaitMs)
		}
	}

	if len(entries) == 0 {
		return nil
	}

	var best flowcontrol.FlowQueueAccessor
	bestScore := math.Inf(-1)

	for id, e := range entries {
		// Invert service: lower attained service → higher score.
		normService := 1 - rangeNormalize(e.service, minService, maxService)
		normWait := rangeNormalize(e.headWaitMs, minWait, maxWait)
		score := s.weightService*normService + s.weightHeadWait*normWait
		if score > bestScore {
			bestScore = score
			best = queues[id].Queue
		}
	}

	return best
}

// OnPreRequest charges the dispatched request an estimate when chargeEstimateAtDispatch is set:
// its prompt tokens plus the program's mean completed output tokens. Without it, a program is
// charged only at completion, so it keeps winning Pick while its earlier dispatches are in flight.
func (s *LASStrategy) OnPreRequest(_ *ProgramMetrics, request *fwksched.InferenceRequest) {
	if !s.chargeEstimateAtDispatch || request == nil {
		return
	}
	promptTokens := 0
	if request.Body != nil {
		promptTokens = request.Body.TokenizedRequest.TokenCount()
	}
	if promptTokens == 0 && request.RequestSizeBytes > 0 {
		promptTokens = max(request.RequestSizeBytes/fwkrequest.BytesPerToken, 1)
	}
	id := programIDFor(request)
	st := s.getOrCreateState(id)
	cost := weightInputToken*float64(promptTokens) + weightOutputToken*st.meanOutput()
	now := time.Now()
	request.PutAttribute(s.estimateKey, lasEstimate{cost: cost, chargedAt: now})
	setProgramGauge(s.attainedServiceTokens, id, st.AddService(cost, now, s.halfLifeSeconds))
}

// OnCompleted charges the actual cost, less what decay has left of any estimate charged at
// OnPreRequest, so the total matches charging only at completion.
func (s *LASStrategy) OnCompleted(_ *ProgramMetrics, request *fwksched.InferenceRequest, response *fwkrh.Response) {
	if request == nil || response == nil {
		return
	}
	promptTokens, completionTokens := response.ChargedTokens(request.Body, request.RequestSizeBytes)
	cost := float64(weightInputToken*int64(promptTokens) + weightOutputToken*int64(completionTokens))
	id := programIDFor(request)
	st := s.getOrCreateState(id)
	now := time.Now()
	if s.chargeEstimateAtDispatch {
		// A request cut short, or never answered by the model server, says nothing about output length.
		if response.TerminationCause == fwkrh.TerminationCauseNatural && !response.IsErrorResponse() {
			st.recordOutput(completionTokens)
		}
		if estimate, ok := fwksched.ReadRequestAttribute[lasEstimate](request, s.estimateKey); ok {
			cost -= estimate.remaining(now, s.halfLifeSeconds)
		}
	}
	service := st.AddService(cost, now, s.halfLifeSeconds)
	setProgramGauge(s.attainedServiceTokens, id, service)
}

func (s *LASStrategy) EvictProgram(id string) {
	s.state.Delete(id)
	if s.attainedServiceTokens != nil {
		s.attainedServiceTokens.DeleteLabelValues(id)
	}
}

func (s *LASStrategy) Collectors() []prometheus.Collector {
	return []prometheus.Collector{s.attainedServiceTokens}
}

func (s *LASStrategy) Consumes() plugin.DataDependencies { return plugin.DataDependencies{} }
