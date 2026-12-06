# Human studies awaiting data collection

## Independent event labels
Draw 120 OTRF events at random (seed 20261205), before viewing predictions. Use the accompanying prepare_cases.py locally. Give separate copies of cases.jsonl to two analysts. Keep the coordinator key private. Show raw telemetry and allow a request for surrounding host events. Hide file paths, source annotations, model outputs and rule matches. Each analyst independently records benign, suspicious, malicious or insufficient evidence, supporting evidence and an optional technique. Preserve both original decisions. A third reviewer resolves disagreements after independent submission. Report class counts, coverage, agreement and adjudicated model scores with uncertainty. A pilot of 120 can have sparse rare classes.

## Human-designed versus LLM-informed rubric
Recruit independent designers and randomize access to cached model rationales. Give each the same fields, Splunk development cases, eight-stratum limit and design time. Record author, elapsed time, resources and a dated hash of each rubric. Evaluate locked implementations on the same independently adjudicated, unseen cases. Compare per-class and macro scores and report designer variability. The existing sigma rules do not establish human authorship under these conditions.

## SOC analyst task
Use a separate case pool with adjudicated answers. Randomize each case to alert-only or alert-plus-explanation, balancing analysts and cases across conditions. Each analyst sees a case only once. Record decision, time to submit, confidence and optional comments. Report analyst and case counts, decision correctness and time by arm, with uncertainty clustered by analyst and case. No participant responses have been collected.
