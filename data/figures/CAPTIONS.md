# Figure captions (English, for slides)

Sessions: **2026-10-08_S01** = Week 1 pilot · **2026-10-15_S02** = Week 2 graded-grip session · **2026-10-16_S01** = upper-arm Myo test.
CCI = co-contraction index = min(flex, ext) / max(flex, ext) × (flex + ext), EMG normalised to each channel's MVC.

---

## Week 1 (2026-10-08_S01)

**2026-10-08_S01_free_vs_dead_box.png — Free vs dead: co-contraction before and after impact**
Pre-impact CCI (−100 to −20 ms, left) and post-contact CCI (0 to 80 ms, right) for every free and dead stroke, split by dynamic (mf, p) and design (alternating vs one stroke per take). Dead strokes are clearly more co-contracted than free strokes before the stick reaches the head; in the alternating takes pre-impact CCI separates them perfectly (AUC 1.00 at mf and p).

**2026-10-08_S01_onset_aligned.png — What the forearm does around each hit**
Median flexor envelope, extensor envelope, CCI and forearm gyro, aligned to the drum onset (0 ms); solid = alternating takes, dotted = blocked takes. Dead strokes ramp up flexor activity and CCI about 100 ms before impact and show a second burst after contact (holding the stick on the head); free strokes peak earlier and relax at contact. The gyro spike ~40 ms after a dead impact is the stick being stopped by the hand. Grey band = window used for pre-impact CCI.

**2026-10-08_S01_rebound_vs_cci.png — Re-hit interval vs pre-impact CCI**
Each point is one motion whose stick hit the pad a second time (double, buzz, and the occasional dead re-trigger); the y-axis is the time to that second hit. Free strokes never re-hit the pad, so they are absent. Points cluster by stroke type and the overall correlation is weak (Spearman ρ = −0.24); the pad cannot measure free-stroke rebound, which needs 240 fps video.

**2026-10-08_S01_gmr_templates.png — Learned stiffness templates (GMM-GMR)**
Stiffness k(t) around each hit (thin lines; k = 0 at the median free CCI, 1 at the median dead CCI), with the Gaussian-mixture-regression mean (black) and ±1 SD (grey). Free strokes stiffen briefly ~120 ms before impact and are loose at contact; dead strokes are stiffest at contact (k ≈ 0.47). These templates are the prototype of the stiffness command sent to the robot for each stroke label.

**2026-10-08_S01_gmr_cv.png — How much of the stiffness can other signals predict?**
R² on held-out blocks for predicting k(τ) (grey) and mean pre-impact k (blue) from: time only, the stroke template (label known), forearm IMU, and video pose. Knowing the stroke label explains the most (R² 0.46); forearm IMU explains 0.20 and video pose nothing. Motion alone does not recover the stiffness.

**2026-10-08_S01_stroke_check.png — Was each stroke played as instructed?**
Every motion of every Week 1 take scored against written stroke rules (PAS rudiment definitions) using only the drum and the IMU, never EMG. Green = correct, amber = off the beat or IMU disagrees with the label, red = wrong stroke. Free and dead are almost all correct; most doubles fail because the second note is only ~69% as loud as the first; buzz rolls show too few detected bounces.

**2026-10-08_S01_fromalt_graded_levels.png / 2026-10-08_S01_fromalt_graded_cv.png — Test run of the graded-grip analysis**
The graded-grip analysis run on Week 1 data with free relabelled as g0 and dead as g3, only to check the pipeline before the real graded session. Not graded data; superseded by the 2026-10-15_S02 figures.

**2026-10-08_S01_T0x_…_overview.png — Take overview (one per take)**
Flexor (blue) and extensor (orange) envelopes (top) and CCI (bottom) over a whole take, with each drum hit as a red line. Used for quality control: dropouts, electrode drift and hit alignment.
- T01 free, mf · T02 dead, mf · T03 free, p · T04 dead, p · T05 double, mf · T06 buzz, mf · T07 free/dead alternating, mf · T08 free/dead alternating, p

---

## Week 2 (2026-10-15_S02)

**2026-10-15_S02_graded_levels.png — EMG tracks four instructed grip levels**
Per grip level g0 (loose) to g3 (grip hard at contact), at mf (top) and p (bottom): pre-impact CCI, pre-impact flexor, pre-impact extensor, post-impact CCI and MIDI velocity. Flexor activation and CCI rise with grip level (pre-impact flexor 28 → 34 → 48 → 94 %MVC at mf) while extensor activity and MIDI velocity stay roughly flat. g0 and g1 are hard to tell apart.

**2026-10-15_S02_graded_cv.png — RQ1: grip level from EMG vs kinematics**
Predicted vs true grip level for held-out bars (ridge regression, 5-fold CV grouped by bar; 128 hits, 32 bars). Kinematic features alone (swing gyro, MIDI velocity) predict nothing (R² −0.20); EMG features predict the level (R² 0.60, accuracy 43% vs 26% chance); adding kinematics to EMG does not help (R² 0.54). EMG minus kinematics: ΔR² = +0.82, 95% CI [0.64, 1.00].

**2026-10-15_S02_free_vs_dead_box.png — Free vs dead, second day**
Same analysis as Week 1 on the alternating takes of a different day, Myo and band rotation. Pre-impact CCI still separates free from dead (AUC 0.82 at mf, 0.80 at p).

**2026-10-15_S02_onset_aligned.png — Forearm activity around each hit, second day**
Onset-aligned medians of flexor, extensor, CCI and gyro for the Week 2 alternating takes (free and dead, mf and p). As in Week 1, dead strokes build flexor activity and CCI before impact and hold it after contact; free strokes are led by an extensor burst just before impact and relax at contact.

**2026-10-15_S02_stroke_check.png — Stroke check, Week 2 takes**
Per-motion check of the Week 2 takes (all single strokes): nearly every motion has exactly one pad hit as required; the few red marks are dead strokes where the stick bounced back onto the head.

**2026-10-15_S02_channels.png — What each of the 8 forearm channels sees**
Left: the Myo band as a cross-section of the forearm, pods in channel order, coloured by calibration (blue flexor, orange extensor, grey border pods that respond to both); the number in each pod is its wrist flexion / extension ratio, a black ring marks channels used for CCI. Right: each channel's mean activation in the fist, wrist-flexion and wrist-extension calibration moves (% of its MVC). Flexor group ch5–7, extensor group ch1 and ch3. Channel numbers change whenever the band is re-donned.

**2026-10-15_S02_T0x_…_overview.png — Take overview (one per take)**
Flexor and extensor envelopes and CCI over the whole take, drum hits as red lines; quality control.
- T01 alternating free/dead, mf (two takes, r5 and r6) · T02 graded g0–g3, mf · T03 graded g0–g3, p · T04 alternating free/dead, p

---

## Upper arm (2026-10-16_S01)

**2026-10-16_S01_channels_upper.png — A second Myo on the upper arm**
Same layout as the forearm channel figure for a Myo on the upper arm (logo over the triceps), from elbow flexion, elbow extension and co-contraction calibration. Biceps channels ch1–2 (flexion/extension 4.8–5.8), triceps channels ch5–6 (0.32–0.33); co-contraction activates both groups (55 / 53 %MVC). Elbow co-contraction maps to the robot's elbow (J4) stiffness.

---

## Across sessions

**strokes_confusion.png — Stroke recognition from the forearm Myo alone**
Confusion matrices (counts) on held-out data; multinomial logistic regression on 25 ms bins from −400 to +300 ms around impact, wearable signals only. Free/dead/double/buzz (Week 1): 99% balanced accuracy. Grip g0–g3 (Week 2): 55% (chance 25%), errors mostly between neighbouring levels. Free vs dead trained on one day and tested on the other (different Myo and band rotation): 96–97%.

**strokes_traces.png — What the stroke classifier sees**
Mean flexor, extensor, CCI and |gyro| traces around impact for each stroke type (Week 1, top) and grip level (Week 2, bottom). Dead and g3 show a large flexor burst and CCI peak at contact; double and buzz show repeated bursts after impact; buzz strokes have the fastest swing.
