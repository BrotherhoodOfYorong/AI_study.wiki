**의사결정트리 (Decision Trees, DTs)**는 분류와 회귀를 위해 사용하는 비모수(非母數, Non-parametric) 지도학습 방법이다. **DT**의 목적은, 데이터 피쳐로부터 도출된 간단한 의사결정 규칙을 학습하여 **목표 변수의 값을 예측**하는 것이다. 트리는 조각 상수 근사치(piecewise constant approximation)이라 할 수 있다.

※ piecewise constant approximation이 무슨 의미인지 잘 모르겠음

예를 들어, 아래의 예제에서 의사결정 트리는 if-then-else 규칙 세트를 이용하여 사인 곡선을 근사하기 위해 데이터를 학습한다. 트리가 깊어질수록, 모델은 더 핏(fit)해지고 의사결정 규칙은 복잡해진다.

image::https://scikit-learn.org/stable/_images/sphx_glr_plot_tree_regression_001.png[의사결정트리 그래프 예제]