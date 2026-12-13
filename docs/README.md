# Documentation index

Start with the [project README](../README.md) for installation and usage, and
[CONTRIBUTING.md](../CONTRIBUTING.md) for the development workflow.

## Using the tool

- [Score estimates and provenance](score-estimates.md): what each score means and what it does not measure.
- [Versioned model exports and offline comparison](model-exports.md): the `--json` export format and `compare`.
- [Metadata memory scenarios](metadata-memory-scenarios.md): memory planning from saved model facts.
- [Shareable diagnostics](doctor.md): collecting a report to attach to an issue.
- [Operation-specific support evidence](support-matrix.md): which operations are tested on which platforms.

## Downloads

- [Hugging Face download identity](hf-download-identity.md): exact file, revision and destination planning.
- [Managed selected-file removal and download shutdown](managed-download-removal.md)
- [Bounded Hugging Face recovery acceptance](hf-recovery-acceptance.md)
- [In-process download refactor validation](inprocess-downloads-validation.md)
- [Windows download pilot: 2026-10-16](windows-download-pilot-2026-10-16.md)

## Providers and runtime

- [Responsive provider discovery](provider-discovery.md)
- [Hugging Face detail request contract](hf-detail-contract.md)
- [Bounded Ollama search metadata concurrency](ollama-search-performance.md)
- [Bounded native Windows Ollama acceptance](ollama-live-acceptance.md)
- [Bounded local runtime calibration](runtime-calibration.md)
- [Runtime validation and continuation baseline](runtime-validation.md)
- [Responsive hardware startup](hardware-startup.md)

## Performance measurements

- [Local startup measurements](startup-measurements.md)
- [Results table refresh measurements](results-table-measurements.md)

## Packaging and releases

- [Release evidence and promotion gates](release-readiness.md)
- [Build-once package candidates](build-once-candidates.md)
- [Installation outside the checkout](installed-package-validation.md)
- [Qualified candidate restore rehearsal](qualified-candidate-restore.md)
- [SQLite candidate compatibility rehearsal](sqlite-compatibility-rehearsal.md)
- [Candidate-bound pilot acceptance](pilot-acceptance.md)
- [Industry comparison and release readiness](industry-readiness.md)
- [Release notes for 1.0.1](archive/RELEASE_NOTES_1.0.1.md) (archived)

## Project structure and decisions

- [Repository structure](structure.md)
- [Documentation maintenance](maintenance.md)
- [ADR 0001: Separate remote Ollama catalog discovery from local model facts](adr/0001-ollama-catalog-source.md)
- [`evidence/`](evidence/): raw JSON reports that the validation documents above cite.

## Maintainer notes and planning history

- [`../.planning/`](../.planning/): maintainer working notes kept current as
  described in [documentation maintenance](maintenance.md): the active roadmap,
  a continuation record, and current-state codebase references
  (architecture, stack, testing, integrations, concerns).
- [`superpowers/plans/`](superpowers/plans/): dated implementation plans for
  past changes, kept as history. Current behaviour is described by the
  documents above and by the code.
