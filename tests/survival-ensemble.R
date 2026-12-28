# Base-R regression tests: no new test dependencies and no production data.
suppressPackageStartupMessages(library(deepTL))
source_file <- Sys.getenv("DEEPTL_TEST_SOURCE")
if(nzchar(source_file)) {
  implementation <- new.env(parent = asNamespace("deepTL"))
  sys.source(source_file, envir = implementation)
} else implementation <- asNamespace("deepTL")
ensemble <- get("ensemble_dnnet", implementation)
loss_function <- get(".survival_ensemble_loss", implementation)
checks <- 0L
check <- function(name, expression) {
  force(expression)
  checks <<- checks + 1L
  cat(sprintf("PASS %02d: %s\n", checks, name))
}
equal <- function(actual, expected, tolerance = 1e-10) {
  stopifnot(isTRUE(all.equal(actual, expected, tolerance = tolerance, check.attributes = FALSE)))
}
errors <- function(expression, pattern) {
  message <- tryCatch({force(expression); "NO ERROR"}, error = conditionMessage)
  stopifnot(grepl(pattern, message, fixed = TRUE))
}
# Independent reference: construct each event's complete risk set explicitly.
reference_loss <- function(time, event, risk) {
  contributions <- vapply(which(event == 1), function(i) {
    risk_set <- risk[time >= time[i]]
    largest <- max(risk_set)
    largest + log(sum(exp(risk_set - largest))) - risk[i]
  }, numeric(1))
  mean(contributions)
}
time <- c(1, 2, 2, 3, 5, 5, 7)
event <- c(1, 1, 0, 1, 1, 0, 1)
risk <- c(.4, -.8, .2, 1.1, -.4, .6, -.2)
check("Breslow loss matches explicit inclusive risk sets with ties/censoring", {
  equal(loss_function(time, event, risk), reference_loss(time, event, risk))
})
check("Breslow loss agrees with survival::coxph offset likelihood", {
  fit <- survival::coxph(survival::Surv(time, event) ~ offset(risk), ties = "breslow")
  equal(loss_function(time, event, risk), -tail(fit$loglik, 1) / sum(event))
})
check("loss is normalized by events, not observations", {
  total <- reference_loss(time, event, risk) * sum(event)
  equal(loss_function(time, event, risk), total / sum(event))
  stopifnot(abs(total / length(time) - loss_function(time, event, risk)) > .01)
})
check("large additive risk shifts preserve the loss without overflow", {
  equal(loss_function(time, event, risk + 1000), reference_loss(time, event, risk))
  equal(loss_function(time, event, risk - 1000), reference_loss(time, event, risk))
})
check("wide dynamic range and an extreme censored risk remain finite", {
  extreme <- c(-1000, 1000, 900, -900, 700, -800, 0)
  equal(loss_function(time, event, extreme), reference_loss(time, event, extreme))
})
check("tied-time and row order do not change risk sets", {
  indices <- c(7, 6, 5, 4, 3, 2, 1)
  equal(loss_function(time[indices], event[indices], risk[indices]),
        reference_loss(time, event, risk))
})
check("one event and one-observation samples are supported", {
  equal(loss_function(1, 1, 1000), 0)
  e <- c(0, 1, 0, 0, 0, 0, 0)
  equal(loss_function(time, e, risk), reference_loss(time, e, risk))
})
check("zero-event or invalid inputs fail explicitly", {
  errors(loss_function(time, rep(0, length(time)), risk), "at least one observed event")
  errors(loss_function(time, event, risk[-1]), "finite times/risks")
  errors(loss_function(time, event, replace(risk, 1, Inf)), "finite times/risks")
  errors(loss_function(time, replace(event, 1, NA), risk), "finite times/risks")
})

# Exercise the real ensemble function with deterministic stand-ins only for
# network fitting/prediction and bootstrap draws. Namespace/global state is untouched.
# The filtering and loss code under test is not replaced.
replace_fitter <- function(expr) {
  if(identical(expr, quote(deepTL::dnnet))) return(as.name("fixture_fit"))
  if(is.call(expr)) for(i in seq_along(expr)) expr[[i]] <- replace_fitter(expr[[i]])
  expr
}
fixture <- function(predictions, training_rows = NULL, type = "survival",
                    time = 1:ncol(predictions), event = rep(1, length(time)),
                    min.keep = 1L, prop.keep = 1, best.opti = TRUE, fun = ensemble) {
  n <- ncol(predictions)
  if(is.null(training_rows)) training_rows <- rep(list(1:2), nrow(predictions))
  object <- deepTL::importDnnetSurv(x = cbind(seq_len(n), seq_len(n)^2),
                                    y = time, e = event)
  scope <- new.env(parent = environment(fun))
  scope$iteration <- 0L
  scope$loss_sizes <- integer()
  scope$splitDnnet <- function(object, split) {
    scope$iteration <- scope$iteration + 1L
    deepTL::splitDnnet(object, training_rows[[scope$iteration]])
  }
  scope$fixture_fit <- function(...) methods::new("dnnet", model.type = type,
    model.spec = list(fixture_prediction = predictions[scope$iteration, ]))
  scope$predict <- function(object, ...) object@model.spec$fixture_prediction
  scope$.survival_ensemble_loss <- function(time, event, log_risk) {
    scope$loss_sizes <- c(scope$loss_sizes, length(time))
    loss_function(time, event, log_risk)
  }
  body(fun) <- replace_fitter(body(fun))
  environment(fun) <- scope
  model <- fun(object, n.ensemble = nrow(predictions), esCtrl = list(),
               min.keep = min.keep, prop.keep = prop.keep,
               best.opti = best.opti, verbose = FALSE)
  list(model = model, sizes = scope$loss_sizes, object = object)
}
predictions <- rbind(-(1:8), rep(0, 8), 1:8)
check("automatic filtering retains the lowest OOB-loss network", {
  f <- fixture(predictions)
  stopifnot(identical(f$model@keep, c(TRUE, FALSE, FALSE)))
  stopifnot(all(diff(f$model@loss) > 0))
  for(i in 1:3) equal(f$model@loss[i], reference_loss(3:8, rep(1, 6), predictions[i, 3:8]))
})
check("all candidate ensemble losses use the full training set", {
  f <- fixture(predictions, training_rows = list(1:2, 1:3, 1:4))
  stopifnot(identical(f$sizes, c(6L, 5L, 4L, 8L, 8L, 8L)))
})
check("minimum retained count is honored", {
  f <- fixture(predictions, min.keep = 2)
  stopifnot(identical(f$model@keep, c(TRUE, TRUE, FALSE)))
})
check("one model, two models, and min.keep equal to ensemble size work", {
  stopifnot(all(fixture(predictions[1, , drop = FALSE])$model@keep))
  stopifnot(identical(fixture(predictions[1:2, ])$model@keep, c(TRUE, FALSE)))
  stopifnot(all(fixture(predictions, min.keep = 3)$model@keep))
})
check("cutoff ties retain all equally ranked networks", {
  p <- rbind(predictions[1, ], predictions[1, ], predictions[3, ])
  stopifnot(identical(fixture(p)$model@keep, c(TRUE, TRUE, FALSE)))
})
check("equal candidate losses favor the larger ensemble", {
  p <- matrix(0, 3, 8)
  stopifnot(all(fixture(p)$model@keep))
})
check("prop.keep override and vector masks use the best survival losses", {
  stopifnot(identical(fixture(predictions, prop.keep = .25)$model@keep,
                      c(TRUE, TRUE, FALSE)))
  masks <- fixture(predictions, prop.keep = c(1, .25))$model@keep
  stopifnot(identical(unname(masks[1, ]), c(TRUE, FALSE, FALSE)))
  stopifnot(identical(unname(masks[2, ]), c(TRUE, TRUE, FALSE)))
})
check("best.opti FALSE leaves all networks unless a proportion is specified", {
  stopifnot(all(fixture(predictions, best.opti = FALSE)$model@keep))
  stopifnot(identical(fixture(predictions, best.opti = FALSE, prop.keep = .25)$model@keep,
                      c(TRUE, TRUE, FALSE)))
})
check("ensemble scoring handles event ties and large scores end to end", {
  t <- c(1, 1, 2, 3, 4, 4, 5, 6)
  e <- c(1, 0, 1, 1, 0, 1, 1, 1)
  f <- fixture(predictions + 1000, time = t, event = e)
  stopifnot(all(is.finite(f$model@loss)))
  for(i in 1:3) equal(f$model@loss[i], reference_loss(t[3:8], e[3:8], predictions[i, 3:8]))
})
check("an event-free OOB sample is rejected instead of assigned perfect loss", {
  errors(fixture(predictions, event = c(1, 1, 0, 0, 0, 0, 0, 0)),
         "at least one observed event")
})
check("deterministic filtering consumes no random numbers", {
  set.seed(219)
  state <- .Random.seed
  fixture(predictions)
  stopifnot(identical(state, .Random.seed))
})
cat(sprintf("All %d survival ensemble regression checks passed.\n", checks))
