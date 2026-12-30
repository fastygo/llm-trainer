package trainer

import (
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/entity"
	"github.com/fastygo/server/pkg/ports"
)

// Bind checks that the dataset schema has the trainer collections and
// declares write guards so run status cannot be flipped through generic CRUD.
func (m *Module) Bind(model entity.Model) (ports.ModuleBinding, error) {
	r := model.Require("llm-trainer")
	r.Collection(ColDatasets).Collection(ColDatasetItems).
		Collection(ColDatasetVersions).
		Collection(ColEvalSuites).Collection(ColEvalCases).
		Collection(ColExperiments).Collection(ColScores).
		Collection(ColRuns).Collection(ColModels).Collection(ColAdapters).
		Collection(ColSweeps).Collection(ColReviewBatches).
		Collection(ColExports).Collection(ColBundles)
	r.Field(ColRuns, "status", "enum").Values(ColRuns, "status",
		StatusPendingApproval, StatusQueued, StatusRunning, StatusSucceeded, StatusFailed, StatusRejected, StatusCancelled)
	r.Field(ColRuns, "approvalState", "enum").Values(ColRuns, "approvalState",
		ApprovalPending, ApprovalApproved, ApprovalRejected)
	r.Field(ColDatasetItems, "type", "enum").Values(ColDatasetItems, "type",
		"conversation", "feedback", "sft", "dpo", "retrieval")
	if err := r.Err(); err != nil {
		return ports.ModuleBinding{}, err
	}
	return ports.ModuleBinding{
		Guards: []ports.WriteGuard{
			{Collection: ColDatasetItems, Managed: true},
			{Collection: ColDatasetVersions, Managed: true},
			{Collection: ColRuns, Managed: true},
			{Collection: ColModels, Managed: true},
			{Collection: ColAdapters, Managed: true},
			{Collection: ColSweeps, Managed: true},
			{Collection: ColReviewBatches, Managed: true},
			{Collection: ColExports, Managed: true},
			{Collection: ColBundles, Managed: true},
		},
		Indexes: []domain.IndexSpec{
			domain.FieldIndex(ColDatasetItems, "datasetId"),
			domain.FieldIndex(ColDatasetItems, "recordId"),
			domain.FieldIndex(ColDatasetItems, "type"),
			domain.FieldIndex(ColDatasetVersions, "datasetId"),
			domain.FieldIndex(ColRuns, "status"),
			domain.FieldIndex(ColRuns, "datasetId"),
			domain.FieldIndex(ColEvalCases, "suiteId"),
			domain.FieldIndex(ColScores, "experimentId"),
			domain.FieldIndex(ColScores, "caseId"),
			domain.FieldIndex(ColEvalSuites, "status"),
			domain.FieldIndex(ColModels, "promoted"),
			domain.FieldIndex(ColModels, "channel"),
			domain.FieldIndex(ColModels, "runId"),
			domain.FieldIndex(ColAdapters, "fromRunId"),
			domain.FieldIndex(ColAdapters, "parentAdapterId"),
			domain.FieldIndex(ColAdapters, "modelId"),
			domain.FieldIndex(ColAdapters, "status"),
			domain.FieldIndex(ColSweeps, "status"),
			domain.FieldIndex(ColSweeps, "datasetId"),
			domain.FieldIndex(ColRuns, "sweepId"),
			domain.FieldIndex(ColReviewBatches, "status"),
			domain.FieldIndex(ColReviewBatches, "datasetId"),
			domain.FieldIndex(ColDatasetItems, "batchId"),
			domain.FieldIndex(ColDatasetItems, "reviewStatus"),
			domain.FieldIndex(ColExperiments, "modelId"),
		},
	}, nil
}
