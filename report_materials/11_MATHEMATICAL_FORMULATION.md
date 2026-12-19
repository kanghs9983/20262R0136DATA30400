# 논문용 수식과 English pseudocode

### Task, sparse and dense scoring

\[
 \operatorname{R@10}=\tfrac1N\sum_{q=1}^N 1\{y_q\in S_{10}(q)\},
 \quad \operatorname{Oracle@K}(C)=\tfrac1N\sum_q1\{y_q\in C_K(q)\}.
\]
\(y_q\) is the unique target, \(S_{10}\) is the final slate, and \(C_K\) is the ranked candidate set before later additions. Code: main.py validation, stage_audit.py.

\[
 {\rm BM25}(q,d)=\sum_{t\in q} n_{qt}\log(1+\tfrac{M-n_t+0.5}{n_t+0.5})
 \tfrac{f_{td}(k_1+1)}{f_{td}+k_1(1-b+b\,|d|/\bar L)}.
\]
\(n_{qt}\) counts occurrences in the combined query, \(M\) documents, \(n_t\) frequency across documents. \(k_1=1.2,b=.75\). This code’s k1 saturation uses double title counts and a learned corpus vocabulary. main.bm25_index/retrieve.

\[
 v_{td}=(1+\log f_{td})\bigl(\log\tfrac{1+M}{1+n_t}+1\bigr)\quad(f_{td}>0), \
 \operatorname{cos}(h,d)=h^\top d/(\|h\|\|d\|).
\]
TF-IDF then L2 normalization for the sparse/SVD initialization. 96d trainable weighted embedding pooling then L2 for the early dense model; E5 mean mask then L2 for the final text branch. These encoders use the same cosine formula, different inputs and training.

### Objectives and competitive pressure

\[
 \mathcal L_{\rm dense}=\tfrac12[\mathrm{CE}(UV^\top/T,I)+\mathrm{CE}(VU^\top/T,I)],\quad T=.07.
\]
\(U,V\) are two word-drop document views of the same item ordered identically. \(I\) represents the diagonal target indices. LTR replaces document–document pairs with review positives \(y_q\), in-batch gold products and one BM25 non-gold per query.
\[
 \mathcal L_{\rm LTR}=-\sum_{q}\log\tfrac{\exp(s_{q,y_q}/T)}{\sum_{i\in C_B}\exp(s_{qi}/T)}.
\]
\(C_B\) is the deduplicated sampled product set. Choice fusion uses \(s_{qi}=\beta^\top x_{qi}\) and 4\(\|\beta\|_2^2\) regularization on the natural candidate slate. This is listwise softmax, not LambdaRank or pair logistic. main.fit_encoder, neural.py, choice_fusion.train.

\[
 a_{qi}=e^{\operatorname{clip}(w_0s_{qi}-w_1,-30,30)},\quad p_{qi}^{(0)}=0,\quad
 o_{qi}^{(t)}=\frac{a_{qi}}{1+\max(0,\sum_{j\ne i}a_{qj}e^{-p_{qj}^{(t)}})},\quad
 p_{qi}^{(t+1)}=\log(1+\max(0,\sum_{q'}o_{q'i}^{(t)}-o_{qi}^{(t)})).
\]
After 10 iterations \(s'_{qi}=w_0s_{qi}-w_1-p_{qi}^{(10)}\). Offer denominator is within-query competition excluding the candidate's own term; numerator is the unpriced \(a_{qi}\), as in outside_pressure.clear. Updates use a catalog bincount and the same pre-update prices for all queries. No convergence threshold. Final mean reads the frozen \(s'\).

### Long-document conditional adjustment

Let \(b_{qr}\) be the centered, normalized buyer vector for reviewer \(r\), and \(h_m\) the separately trained residual map for gold or expanded head. Let \(v_i^{384}\) and \(v_i^{144}\) be the corresponding product vectors. For \(\bar b_{qm}=\frac15\sum_r\operatorname{norm}(b_{qr}+h_m(b_{qr}))\),
\[
 \delta_{qi}=\alpha\,16\left[\tfrac12(\bar b_{qg}+\bar b_{qp})^\top v_i^{384}
             -(\tfrac15\sum_r b_{qr})^\top v_i^{144}\right],\qquad\alpha\simeq0.601848.
\]
Each review vector is normalized before pooling. The averaged buyer vector is not renormalized again in donor_contrast.measure, which computes the gathered dot product. References are leaf384_export.load_heads and leaf384_submission.predict. A menu is ordered by incumbent status then archived score. It has \(k_q\) covered incumbents and at most four challengers, with reassigned original sorted gaps \(P_{qi}\). Select the best \(k_q\) by \(P_{qi}+\delta_{qi}\), stable ties in menu order. Slots outside this menu are held fixed. leaf384_v649.menus/decide.

### Algorithm — Preserve reference slots while scoring cold candidates

~~~text
Input: five reviews, catalog, archived v649 candidate scores and slate
Compute channel nominations and the grouped candidate scores upstream
Re-use the archived 10-round competition-adjusted candidate scores
For each query:
    form a cold menu of scored incumbents and up to four challengers
    score the menu with the gold-only and pseudo-expanded projections
    average their long-document scores and subtract shared short evidence
    add the calibrated difference to the archived menu-score gaps
    select the best k menu items, stably breaking score ties
    replace the k eligible positions and preserve all other positions
Return ten distinct catalog IDs per query in the provided order
~~~
