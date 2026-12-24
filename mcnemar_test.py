import json

import numpy as np
from scipy.stats import binomtest

from compare_hierarchical import Direct, Hierarchical
from utils import RESULTS_DIR, TEST_DIR, TRAIN_DIR, get_class_names, load_data


def main():
    """Test if the direct CNN is significantly better than the hierarchical one."""

    class_names = get_class_names()

    X_train, y_train = load_data(TRAIN_DIR, class_names)
    X_test, y_test = load_data(TEST_DIR, class_names)

    direct = Direct()
    hier = Hierarchical(class_names)
    direct.fit_database(X_train, y_train)
    hier.fit_database(X_train, y_train)

    direct_right = direct.predict(X_test)[0].argmax(axis=1) == y_test
    hier_right = hier.predict(X_test)[0].argmax(axis=1) == y_test

    # McNemar only looks at drawings where exactly one approach is right
    only_direct = int((direct_right & ~hier_right).sum())
    only_hier = int((~direct_right & hier_right).sum())
    p_value = binomtest(only_direct, only_direct + only_hier, 0.5).pvalue

    # 95 % confidence interval for the accuracy of the direct CNN
    n = len(y_test)
    acc = direct_right.mean()
    ci = 1.96 * np.sqrt(acc * (1 - acc) / n)

    print(f"Direct: {acc:.2%}")
    print(f"Hierarchical: {hier_right.mean():.2%}")
    print(f"Only direct right: {only_direct}")
    print(f"Only hierarchical right: {only_hier}")
    print(f"p-value: {p_value:.4f}")
    print(f"95 % CI: ±{ci:.2%}")

    results = {
        "n_test": n,
        "accuracy_direct": float(acc),
        "accuracy_hierarchical": float(hier_right.mean()),
        "only_direct_right": only_direct,
        "only_hierarchical_right": only_hier,
        "mcnemar_p_value": float(p_value),
        "ci95_half_width_direct": float(ci),
    }
    path = RESULTS_DIR / "mcnemar_test.json"
    path.write_text(json.dumps(results, indent=4))
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
