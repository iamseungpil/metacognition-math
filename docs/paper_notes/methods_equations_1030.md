# 방법 설명과 수식 (2026-10-30)

이 문서는 내부 결과 사이트(`mc_site/site_v6`)의 «방법» 절과 같은 내용이다. 논문에서 다시 쓰기 위한 마크다운이다.
수식은 공개 코드(`/hdd_data/seungpil/ext/self-distillation-analysis`)와 우리 코드(`mc/`)를 읽고 맞췄다.
만든 스크립트: `/hdd_data/seungpil/mc_site/tools_v5/build_1030.py` (사이트와 이 문서를 같은 소스에서 만든다).

## 확인 메모 (꼭 읽을 것)

- **B의 교사 가중 β**: 요청 메모는 β = 0.5 × coef 였다. 코드는 `PFX_OPSD_COEF`(스텝 1~10에 1, 이후 0.25)만 곱한다 (`mc/ref_worker.py` 79줄, `mc/train_hook.py` 424-436줄). `PFX_DISTILL=0.5` 는 교사 항을 켜는 조건이고 손실에 곱해지지 않는다. 이 문서는 코드를 따라 β_s = coef 로 적었다. 코드 확인 필요: 다른 곱셈이 있는지.
- **최대 응답 길이**: 기준 방법은 12,288 토큰, 앞부분 고정 팔(B, GRPO + 앞부분 고정)은 7,168 토큰 (프롬프트는 앞부분 포함 최대 9,000). 통일 여부는 결정 대기.
- **RLRT**: yaml 기본값은 ε_w=1.0, 감쇠 200스텝이다. 실행 스크립트(`a130_pub_train.sh` 39-41줄)가 ε_w=0.5, 30스텝으로 덮어쓴다.
- **SDPO(EMA), RLSD(논문 문장)** 는 이번 주에 추가한 코드다. 2스텝 시험은 통과했다. 코드 확인 필요: EMA 교사 저장과 재개, 동기화.
- SDPO의 상위 100개 토큰은 학생 분포에서 고른 뒤 교사에도 같은 자리를 쓴다 (`dp_actor.py` 393-416줄을 읽음).

## 기호

- $x$: 문제
- $a$: 고정 첫 시도 (기본 모델의 풀이, 끝에 $\boxed{X}$)
- $y_i$: i번째 응답 (앞부분 고정 팔에서는 이어쓰기)
- $G=8$: 문제당 응답 수
- $R_i,\ A_i$: 보상, 이점
- $g$: 정답
- $\pi_\theta,\ \pi_{\mathrm{old}},\ \pi_0$: 학생(학습 중), 이번 스텝 시작 때의 학생, 얼린 처음 모델
- $\operatorname{sg}[\cdot]$: 기울기를 막는다 (stop-gradient)
- $s$: 학습 스텝 번호

## PMI (기댐의 크기)

$$\mathrm{PMI}_t=\log p(y_t\mid x,\,a,\,y_{\lt t})-\log p(y_t\mid x,\,y_{\lt t})$$

PMI는 이 토큰의 로그 확률이 첫 시도를 알 때와 모를 때 얼마나 달라지는지 잰다. 값이 클수록 첫 시도에 많이 기댄 토큰이다. 단위는 nat(자연로그 단위)다.

## GRPO

**한 줄 요약.** 그룹 상대 정책 최적화 (Group Relative Policy Optimization). 한 문제에서 응답 8개를 쓰고, 정답 응답은 올리고 틀린 응답은 내린다.

**교사가 보는 입력.**

교사 없음. 학생은 문제만 본다.

**수식.**

- 이점 (같은 문제의 8개 응답끼리 비교)

$$A_i=\frac{R_i-\operatorname{mean}(R_1,\dots,R_G)}{\operatorname{std}(R_1,\dots,R_G)+\epsilon}$$

- 토큰별 확률 비율

$$\rho_{i,t}=\frac{\pi_\theta(y_{i,t}\mid x,\,y_{i,\lt t})}{\pi_{\mathrm{old}}(y_{i,t}\mid x,\,y_{i,\lt t})}$$

- 손실 (자른 비율, token-mean)  (메모: 음수 이점에는 verl 기본 dual-clip(c=3)도 걸린다.)

$$\mathcal{L}_{\mathrm{GRPO}}=-\frac{1}{\sum_i |y_i|}\sum_{i=1}^{G}\sum_{t=1}^{|y_i|}\min\!\Big(\rho_{i,t}A_i,\ \operatorname{clip}\big(\rho_{i,t},\,1-\varepsilon_{\ell},\,1+\varepsilon_{h}\big)A_i\Big),\qquad \varepsilon_\ell=0.2,\ \varepsilon_h=0.28$$

**쉬운 풀이.**

- 같은 문제에서 응답 8개를 쓴다. 정답 응답의 점수는 평균보다 높다. 오답 응답의 점수는 평균보다 낮다.
- 점수가 높은 응답의 토큰은 확률이 오른다. 점수가 낮은 응답의 토큰은 확률이 내린다.
- 비율 ρ를 [0.8, 1.28] 안으로 자른다. 한 번에 너무 많이 바뀌지 않는다.
- 8개가 모두 맞거나 모두 틀리면 A=0 이다. 그 문제에서는 배우는 것이 없다.

*설정: 893문제, 스텝당 32문제 × 8응답, 학습률 1e-6, KL 0, 이점을 표준편차로 나눔. 보상 R은 최종 \boxed 가 정답이면 1, 아니면 0 이다.*

## GRPO + 앞부분 고정

**한 줄 요약.** GRPO와 같다. 단, 8개 응답이 모두 같은 «고정 첫 시도» 뒤에서 이어 쓴다. 교사는 없다.

**교사가 보는 입력.**

```text
<|im_start|>system
{system: Solve the mathematics problem. Work through it step by step. ...}<|im_end|>
<|im_start|>user
{문제 x}<|im_end|>
<|im_start|>assistant
{고정 첫 시도 a: 기본 모델의 풀이, \boxed{X} 까지}   <- 입력 (학습 대상 아님)
{학생의 이어쓰기 y_1 ... y_(t-1)}                    <- 학습 대상
```

학생이 보는 입력이다. 첫 시도 a는 기본 모델이 쓴 풀이이고 \boxed{X}에서 끝난다. a는 입력이고 손실에 들어가지 않는다.

**수식.**

- 비율 (첫 시도 a를 조건에 추가)

$$\rho_{i,t}=\frac{\pi_\theta(y_{i,t}\mid x,\,a,\,y_{i,\lt t})}{\pi_{\mathrm{old}}(y_{i,t}\mid x,\,a,\,y_{i,\lt t})}$$

- 보상

$$R_i=\mathbb{1}\big[\operatorname{ans}(a\oplus y_i)=g\big]\quad(\text{잘린 응답은 }-0.5)$$

- 손실: 위 GRPO 식과 같고, 합은 이어쓰기 토큰만

$$\mathcal{L}=\mathcal{L}_{\mathrm{GRPO}}\ \text{with}\ \rho\ \text{and}\ R\ \text{above}$$

**쉬운 풀이.**

- 응답 8개가 같은 첫 시도 a 뒤에서 시작한다. a는 입력이다. a를 쓰는 법은 배우지 않는다.
- a 뒤에 이어 쓴 토큰만 손실에 들어간다. 최종 답은 이어쓰기의 마지막 \boxed 로 채점한다. 새 박스가 없으면 a의 답 X로 채점한다.
- 교사 항이 없다. B에서 교사 항만 뺀 대조군이다.

*공통 추가 설정 (B와 같음): 잘린 응답의 보상 −0.5, 맞은 첫 답을 뒤집어 틀리면 벌 ×2, 같은 답을 3번 넘게 되풀이하면 작은 벌 0.25. 응답 최대 7,168 토큰, 프롬프트 최대 9,000 토큰. 데이터는 같은 893문제 (문제당 앞부분 1~2개, 1,190행).*

## Pair-SFT

**한 줄 요약.** 지도 미세조정 (SFT). 틀린 첫 시도 뒤에 «고쳐 쓰겠다»는 문장과 맞은 풀이를 붙인 글로 학습한다.

**교사가 보는 입력.**

```text
<|im_start|>system
{system: Solve the mathematics problem. Work through it step by step. ...}<|im_end|>
<|im_start|>user
{문제 x}<|im_end|>
<|im_start|>assistant
{틀린 첫 시도 a⁻, \boxed{X} 까지}           <- 손실 없음 (입력)
{열린 수식을 닫는 문장, 필요할 때만}              <- 여기부터 손실 있음
Wait, there might be an error in the solution above because of a lack of understanding of the question. Let me correct the error, if any, and rewrite the solution.
{맞은 풀이 y⁺: 기본 모델이 같은 문제에서 쓴, 잘리지 않은 맞은 풀이}<|im_end|>
```

손실은 «손실 있음»으로 표시한 부분(닫는 문장 c, 다리 문장 b, 맞은 풀이 y⁺)에만 건다. 다리 문장은 SCoRe 논문의 2번째 턴 지시를 1인칭으로 바꾼 것이다.

**수식.**

- 손실 (목표 부분만)

$$\mathcal{L}_{\mathrm{SFT}}=-\frac{1}{N}\sum_{(x,\,a^-,\,\tau)}\sum_{t=1}^{|\tau|}\log \pi_\theta\big(\tau_t\mid x,\,a^-,\,\tau_{\lt t}\big),\qquad \tau=[\,c\,;\,b\,;\,y^+\,],\quad N=\sum|\tau|$$

**쉬운 풀이.**

- 기본 모델이 틀린 첫 시도 a⁻를 쓴 문제를 모은다. 같은 문제의 맞은 풀이 y⁺도 따로 고른다.
- a⁻ 뒤에 «틀렸을지 모른다. 고쳐 쓰겠다.» 문장 b와 y⁺를 붙인다.
- 붙인 부분만 정답으로 보고 학습한다. a⁻는 입력일 뿐이다.
- 보상도 교사도 없다. 정답 풀이를 직접 보여 주는 가장 단순한 비교군이다.

*설정 (주 표, 공유 893문제): 쌍 1,683개, 틀린 첫 시도 947행, 92번 갱신 = 약 3.5 에폭. 학습률 1e-5, 배치 64, AdamW (wd 0.01), 웜업 3% 후 코사인, grad clip 1.0. 예전 Pair-SFT (실험 2 표): 쌍 2,188개, 120번 갱신.*

## SDPO

**한 줄 요약.** Self-Distillation Policy Optimization (논문 2601.20802). 같은 그룹의 맞은 응답을 읽은 교사의 분포로, 학생 분포를 당긴다. 정책 경사 항은 없다.

**교사가 보는 입력.**

```text
<|im_start|>system
{system: Solve the mathematics problem. Work through it step by step. ...}<|im_end|>
<|im_start|>user
{문제 x}
Correct solution:

{같은 그룹의 맞은 응답 1개: 전체 글}



Correctly solve the original question.<|im_end|>
<|im_start|>assistant
{학생의 응답 y_1 ... y_(t-1)}
```

형제 = 그룹에서 보상 ≥ 0.5 인 첫 응답 (번호순). 자기 자신은 뺀다. 맞은 형제가 없는 응답은 손실 0 이다. 확인: 교사 프롬프트 덤프 pub_sdpo_s3.teacher.jsonl.

**수식.**

- 교사와 형제 선택

$$p_T=p_{\theta_T}\big(\cdot\mid x_T^{(i)},\,y_{i,\lt t}\big),\quad x_T^{(i)}=x\oplus\text{“Correct solution: ”}\oplus y_{j(i)},\quad j(i)=\min\{j\ne i:R_j\ge 0.5\},\quad m_i=\mathbb{1}[\,j(i)\text{ exists}\,]$$

- 토큰별 거리: 옌센-섀넌 발산 (JSD, α=0.5)

$$\mathrm{JSD}_{i,t}=\tfrac12\,\mathrm{KL}\big(p_\theta\,\|\,M\big)+\tfrac12\,\mathrm{KL}\big(p_T\,\|\,M\big),\qquad M=\tfrac12\,(p_\theta+p_T)$$

- 손실

$$\mathcal{L}_{\mathrm{SDPO}}=\frac{\sum_i m_i\sum_t \operatorname{sg}\big[\min(\rho_{i,t},\,2)\big]\;\mathrm{JSD}_{i,t}}{\sum_i m_i\,|y_i|}$$

- 교사 가중치: 지수 이동 평균 (EMA)  (메모: sdpo_ema 팔은 이번 주에 추가한 코드다. 스모크 시험 중이다. 코드 확인 필요: EMA 교사 저장과 재개.)

$$\theta_T\leftarrow(1-\tau)\,\theta_T+\tau\,\theta,\qquad \tau=0.05$$

**쉬운 풀이.**

- 맞은 응답 하나를 교사에게 보여 준다. 교사는 그 풀이를 읽고, 학생의 응답을 토큰마다 다시 채점한다.
- 두 분포가 다르면 JSD가 크다. 학습은 JSD를 줄인다. 분포는 학생의 상위 100개 토큰과 나머지 한 묶음으로 줄여 계산한다.
- 맞은 응답이 없는 그룹은 배울 것이 없다. 정답은 형제를 고를 때만 쓰인다.
- 교사 가중치는 학생을 천천히 따라간다. 예전 실행(부록)은 교사를 얼렸다 (τ=0).

*설정: JSD α=0.5, 상위 100 + 꼬리, 중요도 비율 상한 2, 학습률 1e-6 (원 논문 1e-5). 확인: ext/self-distillation-analysis verl/trainer/ppo/core_algos.py 1195-1320줄, verl/workers/actor/dp_actor.py 136-170줄.*

## RLSD

**한 줄 요약.** Self-Distilled RLVR (논문 2604.03128). 방향은 GRPO가 정하고, 정답을 아는 교사가 토큰별 크기만 조절한다. RLVR = 검증 가능한 보상으로 하는 강화학습.

**교사가 보는 입력.**

```text
<|im_start|>system
{system: Solve the mathematics problem. Work through it step by step. ...}<|im_end|>
<|im_start|>user
{문제 x}

Here is a reference solution:
{정답 문자열 g}

After understanding the reference solution, please try to solve this problem using your own approach below.<|im_end|>
<|im_start|>assistant
{학생의 응답 y_1 ... y_(t-1)}
```

논문 문장이다 (주 표의 rlsd_paper 팔). 예전 실행(부록)은 «{문제}\n\nThe correct answer is: {정답}» 문장을 썼다.

**수식.**

- 토큰별 증거 (교사 로그확률 − 학생 로그확률)

$$\Delta_{i,t}=\operatorname{sg}\big[\log p_T(y_{i,t}\mid x_T,\,y_{i,\lt t})-\log \pi_\theta(y_{i,t}\mid x,\,y_{i,\lt t})\big]$$

- 재가중 이점 (λ는 선형으로 줄어듦, S=50)

$$\hat A_{i,t}=A_i\Big((1-\lambda_s)+\lambda_s\operatorname{clip}\big(w_{i,t},\,1-\epsilon_w,\,1+\epsilon_w\big)\Big),\quad w_{i,t}=e^{\operatorname{sign}(A_i)\,\Delta_{i,t}}=\Big(\frac{P_T}{P_S}\Big)^{\operatorname{sign}(A_i)},\quad \epsilon_w=0.2$$

- λ 일정

$$\lambda_s=\lambda_0\max\!\Big(0,\,1-\frac{s-1}{S}\Big),\qquad \lambda_0=0.5$$

- 손실: 위 GRPO 식에서 A_i 대신 Â_{i,t}

$$\mathcal{L}_{\mathrm{RLSD}}=\mathcal{L}_{\mathrm{GRPO}}\big|_{A_i\to\hat A_{i,t}}$$

- 교사: 10스텝마다 현재 모델로 덮어씀  (메모: rlsd_paper 팔은 이번 주에 추가한 코드다. 2스텝 스모크 시험 중이다. 코드 확인 필요: 동기화와 재개.)

$$\theta_T\leftarrow\theta\quad\text{if } s \bmod 10=0$$

**쉬운 풀이.**

- 방향은 GRPO가 정한다. 맞은 응답은 올리고 틀린 응답은 내린다.
- 교사는 정답을 안다. 교사가 학생보다 더 그럴듯하게 본 토큰은 크기를 키운다. 덜 그럴듯하게 본 토큰은 크기를 줄인다.
- 맞은 응답에서는 교사가 좋아하는 토큰을 더 올린다. 틀린 응답에서는 교사가 싫어하는 토큰을 더 내린다.
- 크기 변화는 [0.8, 1.2]로 자른다. λ는 50스텝에 걸쳐 0.5에서 0으로 줄고, 그 뒤는 GRPO와 같다.

*설정: ε_w=0.2, λ 0.5 → 0 (50스텝), 모든 응답에 적용. 확인: core_algos.py 1085-1160줄 (apply_rlsd_advantage_weighting), ray_trainer.py 1614-1630줄 (λ).*

## RLRT

**한 줄 요약.** RLVR with Reversed Teacher (논문 2605.10781). RLSD와 반대로 쓴다. 맞은 응답에서, 교사가 덜 좋아하는 토큰을 더 올려 탐색을 돕는다.

**교사가 보는 입력.**

```text
<|im_start|>system
{system: Solve the mathematics problem. Work through it step by step. ...}<|im_end|>
<|im_start|>user
{문제 x}
Correct solution:

{같은 그룹의 맞은 응답 1개: 전체 글}



Correctly solve the original question.<|im_end|>
<|im_start|>assistant
{학생의 응답 y_1 ... y_(t-1)}
```

교사 입력은 SDPO와 같다. 차이: 자기 자신을 형제로 뺄 수 없다 (맞은 첫 응답은 자기 풀이를 «맞은 풀이»로 본다). 교사는 지금의 학생 자신이다 (가중치를 공유한다).

**수식.**

- 재가중 이점 (맞은 응답만, S=30)  (메모: yaml 기본값은 ε_w=1.0, 감쇠 200스텝이다. 실행 스크립트가 ε_w=0.5, 30스텝으로 덮어쓴다 (a130_pub_train.sh 39-41줄, RLRT 논문 Table 5).)

$$\hat A_{i,t}=\begin{cases}A_i\Big((1-\lambda_s)+\lambda_s\operatorname{clip}\big(P_S/P_T,\,1-\epsilon_w,\,1+\epsilon_w\big)\Big)&A_i\gt 0\\[2pt] A_i&A_i\le 0\end{cases},\qquad \epsilon_w=0.5$$

- λ 일정과 손실은 RLSD와 같다

$$\lambda_s=\lambda_0\max\!\Big(0,\,1-\frac{s-1}{S}\Big),\qquad \lambda_0=0.5$$

**쉬운 풀이.**

- RLSD와 부호가 반대다. 맞은 응답에서 교사가 덜 좋아하는 토큰의 크기를 키운다.
- 교사가 쉽게 고르지 않는 길로 가서도 맞힌 응답을 더 크게 칭찬한다. 목적은 탐색이다.
- 틀린 응답은 GRPO 그대로다.
- λ는 30스텝에 걸쳐 0.5에서 0으로 줄어든다.

*설정: ε_w=0.5, λ 0.5 → 0 (30스텝), 맞은 응답에만 적용, 교사는 지금의 학생(가중치 공유). 확인: core_algos.py 1085-1160줄 (reverse=True, correct_only=True).*

## B (제안 방법): 눈 가린 자기 교사

**한 줄 요약.** «GRPO + 앞부분 고정»에 교사 항을 더한다. 교사는 첫 시도를 보지 못하는 얼린 처음 모델이다. 교사의 상위 32개 토큰 분포로 학생 분포를 당긴다.

**교사가 보는 입력.**

```text
<|im_start|>system
{system: Solve the mathematics problem. Work through it step by step. ...}<|im_end|>
<|im_start|>user
{문제 x}<|im_end|>
<|im_start|>assistant
{학생의 이어쓰기 y_1 ... y_(t-1)}
```

교사가 보는 입력이다. 학생 입력과 다른 점은 하나다: 교사에게는 첫 시도 a가 없다. 쪽지도 없다. 교사는 같은 이어쓰기 y를 처음부터 읽고, 첫 문단 경계 k_i 뒤의 토큰만 손실에 넣는다.

**수식.**

- 손실: GRPO + 교사 KL (토큰 평균)

$$\mathcal{L}_B=\mathcal{L}_{\mathrm{GRPO}}+\beta_s\,\frac{1}{\sum_i|y_i|}\sum_i\sum_{t\ge k_i}\mathrm{KL}_{i,t}$$

- 교사 KL: 교사 상위 32개 토큰에서의 정방향 KL

$$\mathrm{KL}_{i,t}=\sum_{v\in\mathcal V_{i,t}}\hat p_T(v)\,\log\frac{\hat p_T(v)}{p_\theta(v\mid x,\,a,\,y_{i,\lt t})},\qquad\hat p_T(v)=\frac{p_T(v\mid x,\,y_{i,\lt t})}{\sum_{u\in\mathcal V_{i,t}}p_T(u\mid x,\,y_{i,\lt t})}$$

- 토큰 집합과 교사

$$\mathcal V_{i,t}=\text{top-32 tokens of }p_T(\cdot\mid x,\,y_{i,\lt t}),\qquad p_T=p_{\pi_0}\ (\text{얼린 처음 모델, 첫 시도 }a\text{ 없음})$$

- 교사 가중 β_s (스텝 s)  (메모: 요청 메모는 β = 0.5 × coef 였다. 코드는 PFX_OPSD_COEF(1, 스텝 10 뒤 0.25)만 곱한다: mc/ref_worker.py 79줄, mc/train_hook.py 424-436줄. PFX_DISTILL=0.5 는 켜짐 조건이고 손실에는 곱해지지 않는다. 코드 확인 필요: 다른 곱셈이 있는지.)

$$\beta_s=\begin{cases}1&s\le 10\\ 0.25&s\gt 10\end{cases}$$

**쉬운 풀이.**

- 교사는 처음 모델이다. 학생과 달리 첫 시도를 보지 못한다.
- 학생이 쓴 이어쓰기의 각 토큰에 대해, 교사는 «첫 시도를 몰라도 이 토큰을 쓸까?»를 확률 분포로 답한다.
- 학생이 첫 시도에 기대어 쓴 토큰은 교사 분포에서 확률이 낮다. KL 항이 학생 분포를 교사 쪽, 곧 더 평평한 쪽으로 당긴다.
- 정답은 교사에게 가지 않는다. 정답은 GRPO 보상에만 들어간다.
- 기대한 효과: 첫 시도에 기댈수록 더 평평해진다 (가설). 실험 2가 이를 잰다.

*설정: 교사 KL은 잘린 응답 포함 모든 행에 건다. 교사 가중치는 얼린 처음 모델 (PFX_TEACHER 기본값). 추가 설정은 «GRPO + 앞부분 고정»과 같다 (잘린 응답 −0.5, 뒤집기 벌 ×2, 반복 벌 0.25). 확인: mc/train_hook.py 195-300, 387-436줄, mc/ref_worker.py 55-80줄.*

