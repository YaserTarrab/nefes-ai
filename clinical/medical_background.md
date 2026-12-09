\# Medical Background and Dataset Limitations



&#x20;     1. Pneumonia in children

Pneumonia is an infection of the lung parenchyma. Chest radiography is commonly

used as the reference test in pediatric studies, but reading it is subjective:

in a WHO study, 20 readers labelled between 8% and 61% of the same images as

"primary endpoint pneumonia" (Cherian et al., 2005), and in the PERCH study

agreement on consolidation was moderate (kappa = 0.50) (PERCH, 2017).

So the labels are expert opinion, not ground truth.



&#x20;     2. What happens in the lung and how it spreads

In a healthy lung the alveoli are filled with air, which appears black on a

radiograph. In pneumonia the alveoli fill with fluid, inflammatory cells and

pus, so the area becomes denser and appears white. The spread pattern depends

on the type:

\- Lobar pneumonia (typically bacterial): infection spreads between alveoli

&#x20; through small pores (pores of Kohn) and canals of Lambert, filling part or

&#x20; all of a lobe and stopping at pleural boundaries. The bronchi stay relatively

&#x20; air-filled, which creates air bronchograms (Radiopaedia).

\- Bronchopneumonia: infection spreads along the airways and fills the alveoli

&#x20; around the bronchioles in a patchy pattern; patches can merge and mimic

&#x20; lobar pneumonia. It is usually bilateral, while lobar pneumonia is usually

&#x20; unilateral, and both can coexist in one patient (Lower Airway Infections;

&#x20; PMC7310947).

\- Viral     interstitial pneumonia: involves the walls of the alveoli and airways,

&#x20; giving a fine, diffuse, often bilateral pattern (PMC7122935).

In young children the pores of Kohn are underdeveloped, which limits spread

between alveoli and can produce a round, well-defined pneumonia, most often

pneumococcal (GLOWM atlas; Radiopaedia). So pneumonia in children is not

always diffuse: it can be round and focal, lobar, patchy or bilateral.



&#x20;     3. Radiographic findings

Normal: dark lungs with fine vessel markings, and sharp heart and diaphragm

borders. Pneumonia:

\- Consolidation: dense white opacity of part or all of a lobe. The earliest sign

&#x20; can be opacification that obscures the normal vessels (Springer chapter,

&#x20; doi:10.1007/978-3-030-16826-1\_6). This is the WHO "endpoint" finding.

\- Air bronchogram: an air-filled bronchus seen as a dark line inside the white

&#x20; area (GLOWM atlas).

\- Silhouette sign: loss of the heart or diaphragm border next to the opacity,

&#x20; which helps localize it (GLOWM atlas).

\- Other infiltrates: patchy "lacy" densities in both lungs with peribronchial

&#x20; thickening and atelectasis. Commonly linked to viral infection, but the

&#x20; pattern alone does not reliably separate bacterial from viral pneumonia.

\- Pleural effusion: fluid in the lateral pleural space.

\- Pitfall: in children, small atelectasis can look like consolidation.



Our task is binary (Normal vs Pneumonia), so these patterns are merged.



&#x20;     4. Dataset

Kermany et al. (2018): AP chest radiographs of children aged 1-5 years from

Guangzhou Women and Children's Medical Center, taken in routine care; low-quality

scans removed. Kaggle version: 5,856 images (4,273 pneumonia, of which 2,786

bacterial and 1,487 viral; 1,583 normal). Labels: physician grading.

Original split: 5,216 train     16 val

624 test. Our team re-split train/val by patient (Task 02).



&#x20;     5. Limitations

1\. Children 1-5 years only; no extension to infants or adults.

2\. Single center: external generalization is untested.

3\. Labels are physician-assigned, not laboratory-confirmed \[verify].

4\. Official test set is 62.5% pneumonia (an "always pneumonia" model gets

&#x20;  0.625 accuracy), so we report sensitivity, specificity, F1 and AUC.

5\. The test set differs from train (Normal 37.5% vs 25.8%) and about 170

&#x20;  patient IDs overlap with train/val (Task 02), so test results may be optimistic.

6\. Image-level labels only: the model is not told where the disease is, and

&#x20;  localization annotations are not needed for classification.



&#x20;     6. Shortcut learning

A model minimizes error by the easiest route, not necessarily the intended one

(Geirhos et al., 2020). Like a student who memorizes the exam format instead of

the subject, it can score well on this dataset and fail elsewhere. In chest

radiographs, documented shortcuts include text markers and patient positioning

that differ between data sources (DeGrave et al., 2021); other possible sources

are differences in device, exposure or compression between image groups, and

repeated images of the same patient across splits. Models can also stay above

chance when relevant regions are masked (PadChest study, not Kermany:

doi:10.1007/s10278-025-01531-5). On this dataset, a preprint (not peer reviewed,

arXiv:2609.37848) reports that a classifier using only file properties reached

0.992 balanced accuracy within the training pool but 0.496 on the official test.

High AUC therefore does not prove the model uses the lungs. Our checks:

1\. Grad-CAM audit (Task 04): do heatmaps fall on the lungs, or on borders, text

&#x20;  and corners? Grad-CAM is a coarse check, not proof.

2\. Patient-level split (Task 02), class weights, no horizontal flip.

3\. Crop/mask experiment: compare performance on lung-cropped images.

4\. State the limits openly: no external hospital for testing.



&#x20;     7. My image review (Task 01)

Method: random sample per class from train and test. Labels were not changed;

doubtful cases are recorded as "doubtful" for physician review.

