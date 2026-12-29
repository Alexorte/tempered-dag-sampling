# Partition MCMC of BiDAG (Kuipers and Moffa, 2017) with the score of the paper.
#
#   Rscript bidag.R <config.json> <output folder>
#
# Called by competitors.py. Tested with BiDAG 2.1.4. The score is the "bdecat" of BiDAG with three
# changes, made through its user-defined score ("usr"):
#   - the number of states of each variable is that of the network and not the observed one: BiDAG
#     takes it from the data and refuses to score if a state is missing, common with 100 cases;
#   - no penalty per edge (BiDAG has one by default): uniform prior over DAGs;
#   - at most max_parents parents: larger sets score -1e10.
# partitionMCMC does not return the tables of scores, so the internal function
# partitionMCMCplus1sample is called instead, with the default moves of partitionMCMC.
suppressPackageStartupMessages({
  library(BiDAG)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
config <- fromJSON(args[1], simplifyVector = TRUE)
out <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

cpu_time <- function() {
  t <- proc.time()
  t[["user.self"]] + t[["sys.self"]]
}

usr_parameters <- function(initparam, usrpar) {
  initparam$scoreconstvec <- rep(0, initparam$n)
  initparam$maxparents <- usrpar$max_parents
  initparam$Cvec <- usrpar$levels
  initparam$chi <- usrpar$ess
  initparam$pf <- 1
  initparam
}
usr_score <- function(j, parentnodes, n, param) {
  if (length(parentnodes) > param$maxparents) return(-1e10)
  param$type <- "bdecat"
  BiDAG:::DAGcorescore(j, parentnodes, n, param)
}
assignInNamespace("usrscoreparameters", usr_parameters, ns = "BiDAG")
assignInNamespace("usrDAGcorescore", usr_score, ns = "BiDAG")

data <- as.data.frame(read.csv(config$data, check.names = FALSE))
d <- ncol(data)
score <- scoreparameters("usr", data, usrpar = list(
  levels = as.integer(config$levels), ess = config$ess,
  max_parents = as.integer(config$max_parents), pctesttype = "bdecat"))

# The default probabilities of the moves of partitionMCMC
default_moveprobs <- function(nsmall) {
  prob1start <- 40 / 100
  prob1 <- prob1start * 100
  if (nsmall > 3) prob1 <- round(6 * prob1 * nsmall / (nsmall^2 + 10 * nsmall - 24))
  prob1 <- prob1 / 100
  prob2start <- 99 / 100 - prob1start
  prob2 <- prob2start * 100
  if (nsmall > 3) prob2 <- round(6 * prob2 * nsmall / (nsmall^2 + 10 * nsmall - 24))
  prob2 <- prob2 / 100
  p <- c(prob1, prob1start - prob1, prob2start - prob2, prob2, 0.01)
  p / sum(p)
}

# blacklist[i, j] = 1 forbids the edge i -> j
blacklist <- NULL
if (!is.null(config$blacklist)) {
  blacklist <- as.matrix(config$blacklist)
  storage.mode(blacklist) <- "numeric"
}

set.seed(config$seed)
start <- cpu_time()
space <- NULL
if (identical(config$space, "full")) {
  startspace <- matrix(1, d, d)
  diag(startspace) <- 0
  if (!is.null(blacklist)) startspace <- startspace * (1 - blacklist)
} else {
  # The default search space of partitionMCMC: skeleton of the PC algorithm, grown by iterativeMCMC
  startspace <- NULL
  fit <- iterativeMCMC(score, moveprobs = NULL, plus1it = NULL, iterations = NULL,
                       stepsave = NULL, softlimit = config$softlimit, hardlimit = config$hardlimit,
                       verbose = FALSE, chainout = FALSE, scoreout = TRUE, gamma = 1,
                       cpdag = FALSE, mergetype = "skeleton", alpha = config$alpha,
                       alphainit = 0.01, blacklist = blacklist)
  space <- fit$scoretable
  if (!is.null(config$extra)) {   # extra[u, v] = 1 adds u to the possible parents of v
    startspace <- 1 * (as.matrix(space$adjacency) != 0 | as.matrix(config$extra) != 0)
    diag(startspace) <- 0
    space <- NULL
  }
}

iterations <- config$steps
fit <- BiDAG:::partitionMCMCplus1sample(
  param = score, startspace = startspace, blacklist = blacklist, moveprobs = default_moveprobs(d),
  numit = iterations, stepsave = config$stepsave, scoretable = space, DAG = NULL, gamma = 1,
  verbose = FALSE, scoreout = TRUE, compress = TRUE, alpha = 0.05)
cpu <- cpu_time() - start
sample <- fit$traceadd$incidence
if (length(sample) != iterations / config$stepsave + 1) stop("unexpected number of samples")

edges <- list()
for (s in seq_along(sample)) {
  nz <- which(as.matrix(sample[[s]]) != 0, arr.ind = TRUE)
  if (nrow(nz) > 0) edges[[length(edges) + 1]] <- cbind(s - 1, nz[, 1] - 1, nz[, 2] - 1)
}
edges <- if (length(edges)) do.call(rbind, edges) else matrix(numeric(0), 0, 3)
colnames(edges) <- c("sample", "source", "target")
write.csv(edges, file.path(out, "edges.csv"), row.names = FALSE)
write_json(list(steps = (seq_along(sample) - 1) * config$stepsave, cpu_time_s = cpu),
           file.path(out, "meta.json"), digits = NA, auto_unbox = TRUE)
