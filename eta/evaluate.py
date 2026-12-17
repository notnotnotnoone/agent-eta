import statistics


def metrics(true: list, pred: list) -> dict:
    errors = [abs(float(p) - float(t)) for t, p in zip(true, pred, strict=True)]
    return {"mae_s": statistics.fmean(errors), "median_err_s": statistics.median(errors)}
