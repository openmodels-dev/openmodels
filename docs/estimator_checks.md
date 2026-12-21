# Making Your Estimators OpenModels-Friendly

OpenModels saves what `get_params()` returns plus every public fitted attribute ending in `_`.
If your estimator can predict from only those, OpenModels can save and load it with no code of
its own, and two checks in your test suite prove it.

This page is for package authors. It shows the two checks to add, what a failure means and how
to fix it, and the full set of checks for when you want more.

## The contract

OpenModels saves an estimator's params (`get_params(deep=False)`) and its public fitted
attributes ending in `_`. Loading calls the class with the params and sets the attributes back.
So:

- everything `predict`, `transform` and the other inference methods need is a param or a public
  fitted attribute ending in `_`, set in `fit`;
- each of those holds a supported type: numbers, strings, NumPy arrays, SciPy sparse matrices,
  lists, tuples and dicts of those, NumPy random states, and nested estimators.

Private attributes (`_rng`, `_is_fitted`) and objects of other types (a solver, a client, another
library's model object) don't survive a save and load.

These are scikit-learn's own conventions
([Estimated attributes](https://scikit-learn.org/stable/developers/develop.html#estimated-attributes)),
so following them also helps inspection and other serializers.

## Add the checks

Two checks cover the contract. Add them to your tests, one test per estimator and check:

```python
import pytest

from openmodels.utils.estimator_checks import (
    check_estimators_openmodels,
    check_inference_state_is_public,
)

from mypackage import MyRegressor, MyTransformer


@pytest.mark.parametrize(
    "check", [check_inference_state_is_public, check_estimators_openmodels]
)
@pytest.mark.parametrize("estimator", [MyRegressor(), MyTransformer(window=5)])
def test_openmodels(estimator, check):
    check(type(estimator).__name__, estimator)
```

| Check | What it tests |
|---|---|
| `check_inference_state_is_public` | Inference needs only the params and the public fitted attributes ending in `_`. It rebuilds the fitted estimator from just those and compares every inference method. It involves no OpenModels code: it tests the convention. |
| `check_estimators_openmodels` | The fitted estimator survives an OpenModels save and load (JSON by default), with the same result from every inference method. |

Like scikit-learn's checks, each one makes its own data (the data of scikit-learn's
`check_estimators_pickle`, adjusted to the estimator's tags), clones the estimator, sets
`random_state` and fits it. The methods they compare are `predict`, `predict_proba`,
`decision_function`, `transform`, `inverse_transform`, `score_samples` and the other scikit-learn
inference methods your estimator has.

If you have many estimators, build the list from your package's discovery function (for
example `all_estimators()`), so new estimators are checked without anyone adding them.

If OpenModels is an optional test dependency, or your package supports Python versions
OpenModels doesn't (it needs 3.11+), skip the module when it's missing:

```python
pytest.importorskip("openmodels")

from openmodels.utils.estimator_checks import ...  # noqa: E402
```

## What a failure means

Each failure names its cause. Read them in this order:

**The state check fails: your estimator keeps state where scikit-learn says it shouldn't.** The
message names the method and the attributes that weren't copied. Fix it in your code (see
Common fixes below):

```text
MyTransformer needs state beyond its params and public fitted attributes ending in '_':
  transform: AttributeError: 'MyTransformer' object has no attribute '_rng'
attributes not copied: _rng
```

The round trip then fails the same way, listing the attributes that weren't saved.

**Only the round trip fails: a public attribute holds a type OpenModels can't save.** Saving is
refused, and the error names the attribute and the type:

```text
MyRegressor can't be saved with openmodels (json): SerializationError: Can't serialize MyRegressor.solver_ (mypackage._solvers.Solver): no handler for this type
```

Store the arrays the object is built from instead (see below). If the refused type is a general
NumPy, SciPy or scikit-learn type, the gap is in OpenModels: please
[open an issue](https://github.com/openmodels-dev/openmodels/issues).

**"Nothing was compared": a method needs other arguments.** If every inference method raised the
same error on both copies, the check fails rather than passing. Tell it how to call the method
with `extra_calls` (see When the checks need help, below).

## Common fixes

- **Rename fitted state to a public name ending in `_`**: `_half_window` → `half_window_`.
- **Compute derived values where they're used**, from public state, instead of caching them in a
  private attribute in `fit`. If computing them is expensive, store them as a public attribute
  ending in `_`.
- **Don't store helper or solver objects.** Store the arrays they're built from as public
  attributes, and build the object when it's needed (lazily, or in a property).
- **Don't keep a fitted flag.** Replace `self._is_fitted` with scikit-learn's
  `check_is_fitted(self)`, which looks at the public attributes ending in `_`.
- **Random state:** keep `random_state` as a param and create the generator in the method that
  uses it (`check_random_state(self.random_state)`), or store it as a public attribute such as
  `random_state_`. NumPy random states are saved.

## When the checks need help

**A method needs more than `X`, or isn't a standard inference method.** Pass `extra_calls`,
`{method: call(estimator, X, y)}`. An entry for a method the checks already call replaces how
it's called:

```python
EXTRA_CALLS = {
    "MyDetector": {"predict": lambda e, X, y: e.predict(X, y)},
    "MyTransformer": {"transform": lambda e, X, y: e.transform(X, reference=X[:1])},
    "MyModel": {"predict_all_components": lambda e, X, y: e.predict_all_components(X)},
}


def test_openmodels(estimator, check):
    name = type(estimator).__name__
    check(name, estimator, extra_calls=EXTRA_CALLS.get(name))
```

**An estimator takes an already fitted model** (an outlier detector wrapping a fitted PCA,
`SelectFromModel(..., prefit=True)`). Unlike scikit-learn's `clone`, the checks' clone keeps
fitted the estimators an estimator holds as params, at any depth (inside a `Pipeline`, a list, a
dict), so you can check it as your users build it. Fit that model on `make_check_data`, the data
the checks fit on (30 samples, 3 features, adjusted to the estimator's tags), so the shapes
match:

```python
from openmodels.utils.estimator_checks import make_check_data

X, y = make_check_data(HotellingT2(model=PCA(2)))
estimator = HotellingT2(model=PCA(2).fit(X))
```

The fitted model is copied, never changed. scikit-learn's own `check_estimator` can't test such
an estimator: its checks refit it on data of other shapes.

**An estimator subclasses a scikit-learn one that keeps private state on purpose** (for example
`PLSRegression._x_mean`). Called directly, `check_inference_state_is_public` copies only public
attributes, so pass that state as `allowed_private=["_x_mean"]`. The full checks below fill it
in for you.

**A check is skipped.** An estimator whose tags say it doesn't take 2D arrays, or that sets
scikit-learn's `_skip_test` tag, is skipped (`unittest.SkipTest`).

## The full checks

The two checks above are enough to keep your estimators saveable. The full set adds:

- `check_inference_methods_known`: every public method is either an inference method the checks
  call or declared as not inference. Otherwise a method of your own (say, `predict_labels`)
  would never be compared.
- the round trip in every installed format (JSON, YAML, pickle, msgpack), not only JSON.

`openmodels.utils.estimator_checks` follows the layout of scikit-learn's
`sklearn.utils.estimator_checks`, so if your tests already use scikit-learn's
`parametrize_with_checks`, this one takes the same arguments and the test body is the same:

```python
from openmodels.utils import estimator_checks as om


@om.parametrize_with_checks(
    [MyRegressor(), MyTransformer(window=5)],
    extra_calls=lambda est: EXTRA_CALLS.get(type(est).__name__),
    not_inference=["fit_predict_residuals"],
)
def test_openmodels_full(estimator, check):
    check(estimator)
```

Import the module rather than these two functions, so they don't clash with scikit-learn's
`check_estimator` and `parametrize_with_checks`.

Outside pytest, `check_estimator` runs every check and raises the first failure. With
`on_fail=None` it runs them all and returns one result dict per check, as scikit-learn's does:

```python
om.check_estimator(MyRegressor())
```

The full checks run in this order, so the first failure is the cause and not a symptom:
`check_inference_methods_known`, `check_inference_state_is_public`, then
`check_estimators_openmodels` in each format.

`check_inference_methods_known` fails whenever a public method is added, until it's listed in
`extra_calls` or `not_inference`, which is bookkeeping rather than a bug. Many packages run the
two checks above on every pull request and the full checks now and then (scheduled, or by hand).

## Options

| Option | Takes | Used by |
|---|---|---|
| `extra_calls` | `{method: call(estimator, X, y)}`: inference methods not called by default, or called with other arguments | every check that calls inference methods |
| `not_inference` | public methods that aren't inference (they train, configure, or don't read the fitted state), e.g. `["fit_predict_residuals"]`. `fit`, `get_params`, `set_output` and the other scikit-learn ones are known already | `check_inference_methods_known` |
| `allowed_private` | private attribute names inference may read, for scikit-learn subclasses (filled in by the full checks) | `check_inference_state_is_public` |
| `format_name` | the format to save and load in (default `"json"`) | `check_estimators_openmodels` |
| `custom_estimators` | passed to `SklearnSerializer(custom_estimators=...)`. By default, the estimator's class and those of the estimators it holds; pass your package's discovery function to use it instead | `check_estimators_openmodels` |
| `formats` | the formats to test (default: every registered format whose dependencies are installed) | `parametrize_with_checks`, `check_estimator` |
| `expected_failed_checks` | `{check_name: reason}` for checks you know fail, as in scikit-learn. A check name covers every format | `parametrize_with_checks`, `check_estimator` |

In `parametrize_with_checks`, `expected_failed_checks`, `extra_calls` and `not_inference` can be
functions of the estimator, so one decorator covers estimators that need different options.

## Limitations

- `check_inference_state_is_public` copies params whole, so it doesn't see private state inside
  a fitted estimator held as a param (a prefitted model, a fitted `Pipeline` step).
  `check_estimators_openmodels` does: its failure names the missing attribute by its path, e.g.
  `model._scale`.
- The checks use scikit-learn's small check data (30 samples, 3 features). They test what's
  saved, not your estimator's numerical behaviour on real data.
