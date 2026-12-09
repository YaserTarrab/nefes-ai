\# Medical Background and Dataset Limitations



\## 1. Pneumonia in children

Pneumonia is an infection of the lung parenchyma. Chest radiography is commonly

used as the reference test in pediatric studies, but reading it is subjective:

in a WHO study, 20 readers labelled between 8% and 61% of the same images as

"primary endpoint pneumonia" (Cherian et al., 2005), and in the PERCH study

agreement on consolidation was moderate (kappa = 0.50) (PERCH, 2017).

So the labels are expert opinion, not ground truth.



\## 2. Radiographic findings

\- Normal: no consolidation, other infiltrates, or pleural effusion.

\- Consolidation: dense opacity of part or all of a lobe, often with air

&#x20; bronchograms. Typically focal; the WHO endpoint for bacterial pneumonia.

\- Other infiltrates: patchy "lacy" densities in both lungs with peribronchial

&#x20; thickening and atelectasis. Commonly linked to viral infection, but the

&#x20; pattern alone does not reliably separate bacterial from viral pneumonia.

\- Pleural effusion: fluid in the lateral pleural space.

\- Pitfall: in children, small atelectasis can look like consolidation.



Pneumonia is not always diffuse: it can be focal or bilateral. Our task is

binary (Normal vs Pneumonia), so these patterns are merged into one class.



\## 3. Dataset

Kermany et al. (2018): AP chest radiographs of children aged 1-5 years from

Guangzhou Women and Children's Medical Center, taken in routine care; low-quality

scans removed. Kaggle version: 5,856 images (4,273 pneumonia, of which 2,786

bacterial and 1,487 viral; 1,583 normal). Labels: physician grading

Original split: 5,216 train / 16 val /

624 test. Our team re-split train/val by patient (Task 02).سس





Because labels are image-level, the model is not told where the disease is.

High classification performance alone does not show that the model uses lung

findings; this is checked with Grad-CAM (see Task 04).





\## 4. Limitations

1\. Children 1-5 years only; no extension to infants or adults.

2\. Single center: external generalization is untested.

3\. Labels are physician-assigned, not laboratory-confirmed .

4\. Official test set is 62.5% pneumonia (an "always pneumonia" model gets

&#x20;  0.625 accuracy), so we report sensitivity, specificity, F1 and AUC.

5\. The test set differs from train (Normal 37.5% vs 25.8%) and about 170

&#x20;  patient IDs overlap with train/val (Task 02), so test results may be optimistic.

6\. Image-level labels only: the model is not told where the disease is, and

&#x20;  localization annotations are not needed for classification.



\## 5. Shortcut learning

A model can reach high accuracy or AUC using easy correlated features instead

of lung findings (Geirhos et al., 2020). In chest radiographs, documented

shortcuts include text markers and patient positioning (DeGrave et al., 2021),

and models can stay above chance even when relevant regions are masked

(PadChest study, not Kermany: doi:10.1007/s10278-025-01531-5). On this dataset,

a preprint (not peer reviewed, arXiv:2609.37848) reports that a classifier

using only file properties reached 0.992 balanced accuracy within the training

pool but 0.496 on the official test split.

High AUC therefore does not prove the model uses the lungs. Our checks:

patient-level split, class weights, no horizontal flip, and a Grad-CAM audit

(Task 04): do heatmaps fall on the lungs or on borders, text and corners?

Grad-CAM is a coarse check, not proof.

