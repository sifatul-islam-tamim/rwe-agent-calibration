suppressWarnings(library(EmpiricalCalibration))
set.seed(42)
out <- commandArgs(trailingOnly = TRUE)[1]
data(sccs)  # package example: negative controls (trueLogRr==0) and positive controls
nc <- sccs[sccs$groundTruth == 0, ]
null <- fitNull(nc$logRr, nc$seLogRr)
p <- calibrateP(null, sccs$logRr, sccs$seLogRr)
sim <- simulateControls(n = 50 * 3, mean = 0.25, sd = 0.25, trueLogRr = log(c(1, 2, 4)))
model <- fitSystematicErrorModel(sim$logRr, sim$seLogRr, sim$trueLogRr)
ci <- calibrateConfidenceInterval(sim$logRr, sim$seLogRr, model)
write.csv(data.frame(logRr = sccs$logRr, seLogRr = sccs$seLogRr, gt = sccs$groundTruth, p = p),
          file.path(out, "g2_sccs.csv"), row.names = FALSE)
write.csv(data.frame(logRr = sim$logRr, seLogRr = sim$seLogRr, trueLogRr = sim$trueLogRr,
                     calLogRr = ci$logRr, calLb = ci$logLb95Rr, calUb = ci$logUb95Rr),
          file.path(out, "g2_sim.csv"), row.names = FALSE)
write.csv(data.frame(name = c("nullMean", "nullSd", names(model)), value = c(null[1], null[2], model)),
          file.path(out, "g2_params.csv"), row.names = FALSE)
