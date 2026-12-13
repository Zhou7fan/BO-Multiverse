suppressMessages(library(haven)); suppressMessages(library(estimatr))
options(scipen = 999)

lagk <- function(x, k, id, yr) {
  idx <- match(paste(id, yr - k), paste(id, yr))
  x[idx]
}

d <- read_dta("main.dta")
d <- d[order(d$idchild, d$year), ]
for (v in c("earnincrimp","earnincsimp","earnincrsimp","unearnincrsimp","nontaxincrsimp")) d[[v]] <- d[[v]]*d$cpily
d$pretaxinc <- d$earnincrsimp + d$unearnincrsimp + d$nontaxincrsimp
d$trend <- d$year - 1986
d$test <- (2.295/(10000*d$cpily))*d$earnincrsimp
d$x1 <- lagk(d$test,2,d$idchild,d$year)
d$x0 <- as.numeric(!is.na(d$x1) & d$x1==0)
d$x2 <- d$x1^2; d$x3 <- d$x1^3; d$x4 <- d$x1^4; d$x5 <- d$x1^5
L1m <- lagk(d$marrlyimp,1,d$idchild,d$year); L2m <- lagk(d$marrlyimp,2,d$idchild,d$year)
d$getdiv02 <- as.numeric(d$marrlyimp==0 & (L1m==1|L2m==1))
d$getmarr02 <- as.numeric(d$marrlyimp==1 & (L1m==0|L2m==0))
d$getdiv02[is.na(d$marrlyimp)|is.na(L1m)|is.na(L2m)] <- NA
d$getmarr02[is.na(d$marrlyimp)|is.na(L1m)|is.na(L2m)] <- NA
d$flag1 <- as.numeric((2.295/(10000*d$cpily))*d$pretaxinc<10 &
                        (2.295/(10000*lagk(d$cpily,2,d$idchild,d$year)))*lagk(d$pretaxinc,2,d$idchild,d$year)<10)
d$flag1[is.na(d$pretaxinc)|is.na(lagk(d$cpily,2,d$idchild,d$year))|is.na(lagk(d$pretaxinc,2,d$idchild,d$year))] <- NA
odd_yrs <- c(1985,1987,1989,1991,1993,1995,1997,1999)
d$samp4 <- as.numeric(d$year %in% odd_yrs & (!is.na(d$piamatsn)|!is.na(d$piarecsn)|!is.na(d$piarersn)))
d$flag4 <- as.numeric(d$year>=1989 & !is.na(d$getmarr02) & d$getmarr02==0 &
                        !is.na(d$getdiv02) & d$getdiv02==0 & !is.na(d$flag1) & d$flag1)
d$nonpoor <- as.numeric((d$samprandom & d$sampnm)|d$sampnmblack|d$sampnmhisp)
d$earninc0 <- d$earnincrsimp
d$unearninc <- d$unearnincrsimp
sub4 <- d$samp4==1 & d$flag4==1 & d$nonpoor==1
fit4 <- lm(test ~ x0+x1+x2+x3+x4+x5, data = d[sub4, ])
d$earninc4 <- NA_real_
d$earninc4[sub4] <- predict(fit4, newdata = d[sub4, ])*((10000*d$cpily[sub4])/2.295)
keep0 <- d$nonpoor==1 | d$year %in% c(1994,1996,1998)
keep4 <- d$samp4==1 & d$nonpoor==1

mk_csv <- function(rows, pw, ui, tag) {
  x <- d[rows, ]
  out <- data.frame(taxsimid = seq_len(sum(rows)), year = x$year, state = 0,
    mstat = ifelse(x$mstat==3, 1, x$mstat), page = 0, sage = 0, depx = x$depx, dep13 = 0,
    dep17 = x$depchild, dep18 = x$depchild, pwages = pw, swages = 0, dividends = x$dividends,
    intrec = 0, stcg = x$stcg, ltcg = x$ltcg, otherprop = x$otherprop, nonprop = 0,
    pensions = x$pensions, gssi = x$gssi, ui = ui, transfers = x$transfers,
    rentpaid = x$rentpaid, proptax = x$proptax, otheritem = x$otheritem,
    childcare = x$childcare, mortgage = x$mortgage, scorp = 0, pbusinc = 0, pprofinc = 0,
    sbusinc = 0, sprofinc = 0, mtr = 11, idtl = 2)
  ok <- complete.cases(out[, c("mstat","depx","page","sage","dep13","dep17","dep18","pwages",
    "swages","dividends","intrec","stcg","ltcg","otherprop","nonprop","pensions","gssi",
    "ui","transfers","rentpaid","proptax","otheritem","childcare","mortgage")])
  neg <- out$pwages<0 | out$swages<0 | out$dividends<0 | out$pensions<0 | out$gssi<0 |
         out$ui<0 | out$transfers<0 | out$rentpaid<0 | out$proptax<0 | out$otheritem<0 |
         out$childcare<0 | out$mortgage<0
  out <- out[ok & !neg, ]
  for (v in c("pwages","swages","dividends","intrec","stcg","ltcg","otherprop","nonprop",
              "pensions","gssi","ui","transfers","rentpaid","proptax","otheritem",
              "childcare","mortgage","scorp","pbusinc","pprofinc","sbusinc","sprofinc")) out[[v]] <- round(out[[v]], 2)
  write.table(out, sprintf("taxsim_%s.csv", tag), sep=",", row.names=FALSE,
              col.names=TRUE, quote=FALSE, eol="\n")
  invisible(nrow(out))
}
mk_csv(keep0, d$earninc0[keep0], d$unearninc[keep0], "012")
mk_csv(keep0, d$earninc0[keep0], rep(0, sum(keep0)), "011")
mk_csv(keep4, d$earninc4[keep4], rep(0, sum(keep4)), "411")

run_taxsim <- function(tag) {
  inp <- sprintf("taxsim_%s.csv", tag); outp <- sprintf("taxsimout_%s.csv", tag)
  if (file.exists(outp) && file.info(outp)$size > 1000) return(outp)
  rc <- system(sprintf("ssh -T -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null taxsimssh@taxsimssh.nber.org < %s > %s 2>/dev/null", inp, outp))
  if (rc != 0 || !file.exists(outp)) stop("TAXSIM call failed for run ", tag)
  outp
}
invisible(run_taxsim("012")); invisible(run_taxsim("011")); invisible(run_taxsim("411"))

rd <- function(f) {
  txt <- readLines(f)
  txt <- sub(",$", "", txt)
  read.csv(text = txt, header=TRUE, strip.white=TRUE, check.names=FALSE, stringsAsFactors=FALSE)
}
o012 <- rd("taxsimout_012.csv"); o011 <- rd("taxsimout_011.csv"); o411 <- rd("taxsimout_411.csv")
keep012 <- keep0 & !is.na(d$unearninc)

m <- d[keep0, ]
sub4m <- sub4[keep0]
k012 <- which(keep012[keep0])
for (v in c("fedagi012","eitc012","fedinctax012","stateeitc012","statetotcredit012","siitax012",
            "fedagi011","eitc011","fedinctax011","stateeitc011","statetotcredit011","siitax011",
            "fedagi411","eitc411","fedinctax411","stateeitc411","statetotcredit411","siitax411")) m[[v]] <- NA_real_
m$fedagi012[k012] <- o012$v10; m$eitc012[k012] <- o012$v25; m$fedinctax012[k012] <- o012$v28
m$stateeitc012[k012] <- o012$v39; m$statetotcredit012[k012] <- o012$v40; m$siitax012[k012] <- o012$siitax
m$fedagi011 <- o011$v10; m$eitc011 <- o011$v25; m$fedinctax011 <- o011$v28
m$stateeitc011 <- o011$v39; m$statetotcredit011 <- o011$v40; m$siitax011 <- o011$siitax
m$fedagi411[sub4m] <- o411$v10; m$eitc411[sub4m] <- o411$v25; m$fedinctax411[sub4m] <- o411$v28
m$stateeitc411[sub4m] <- o411$v39; m$statetotcredit411[sub4m] <- o411$v40; m$siitax411[sub4m] <- o411$siitax

for (v in c("fedagi012","eitc012","fedinctax012","stateeitc012","statetotcredit012","siitax012",
            "fedagi011","eitc011","fedinctax011","stateeitc011","statetotcredit011","siitax011",
            "fedagi411","eitc411","fedinctax411","stateeitc411","statetotcredit411","siitax411")) {
  m[[v]] <- m[[v]] * (2.295/(10000*m$cpily))
}
m$inc012 <- m$fedagi012 - m$fedinctax012 - m$siitax012 + m$statetotcredit012
for (v in c("ui","otherprop","nontaxincrsimp","earnincrsimp","unearnincrsimp")) m[[v]] <- m[[v]]*(2.295/(10000*m$cpily))
m$totweadimp2 <- m$totweadimp2/(10000*(1/2.295))

m <- m[m$year >= 1985, ]
m$pwages <- (2.295/(10000*m$cpily))*m$pwages
m$piaave <- (m$piamatsn + m$piarersn + m$piarecsn)/3
mu <- mean(m$piaave[m$samprandom==1], na.rm=TRUE); sdd <- sd(m$piaave[m$samprandom==1], na.rm=TRUE)
m$mathread <- (m$piaave - mu)/sdd

L <- function(x, k) lagk(x, k, m$idchild, m$year)
L1m <- L(m$marrlyimp,1); L2m <- L(m$marrlyimp,2); L3m <- L(m$marrlyimp,3); L4m <- L(m$marrlyimp,4)
m$getdiv13 <- as.numeric(L1m==0 & (L2m==1|L3m==1)); m$getmarr13 <- as.numeric(L1m==1 & (L2m==0|L3m==0))
m$getdiv24 <- as.numeric(L2m==0 & (L3m==1|L4m==1)); m$getmarr24 <- as.numeric(L2m==1 & (L3m==0|L4m==0))
m$getdiv04 <- as.numeric(!is.na(m$getdiv02)&m$getdiv02==1 | !is.na(m$getdiv13)&m$getdiv13==1 | !is.na(m$getdiv24)&m$getdiv24==1)
m$getmarr04 <- as.numeric(!is.na(m$getmarr02)&m$getmarr02==1 | !is.na(m$getmarr13)&m$getmarr13==1 | !is.na(m$getmarr24)&m$getmarr24==1)
m$d02mathread <- m$mathread - L(m$mathread,2)
m$d02inc012 <- m$inc012 - L(m$inc012,2)
m$d02eitcsim411new <- m$eitc411 - L(m$eitc011,2) + m$stateeitc411 - L(m$stateeitc011,2)
m$d02nontax <- m$nontaxincrsimp - L(m$nontaxincrsimp,2)
m$d02inc012nontax <- m$d02inc012 + m$d02nontax
m$inc012nontax <- m$inc012 + m$nontaxincrsimp
m$nonpoorsamp <- as.numeric((m$samprandom & m$sampnm)|m$sampnmblack|m$sampnmhisp)
m$flagpretax <- (2.295/(10000*m$cpily))*m$pretaxinc<10 & (2.295/(10000*L(m$cpily,2)))*L(m$pretaxinc,2)<10
m$flagpretax[is.na(m$flagpretax)] <- FALSE
m$flagtot <- abs(m$d02inc012nontax) < 4; m$flagtot[is.na(m$flagtot)] <- FALSE
m$dearn <- m$earnincrsimp - L(m$earnincrsimp,2)
m$drtotwead <- (2.295/10000)*(m$rtotweadimp2 - L(m$rtotweadimp2,2))
c1 <- m$drtotwead < -0.25 & m$dearn < -m$drtotwead
c2 <- m$drtotwead > 0.25 & !is.na(m$drtotwead) & m$dearn > -m$drtotwead
m$flagdwea <- !c1 & !c2; m$flagdwea[is.na(m$flagdwea)] <- FALSE
m$estsamp <- m$nonpoorsamp==1 & m$flagdwea & m$year>=1989 & !is.na(m$getmarr02) & m$getmarr02==0 &
             !is.na(m$getdiv02) & m$getdiv02==0 & m$flagtot & m$flagpretax
needv <- c("d02mathread","d02inc012nontax","d02eitcsim411new","x0","x1","x2","x3","x4","x5",
           "male","yrsbirth","ddd1","ddd3","black","hispanic")
m$esamp0 <- m$estsamp & complete.cases(m[needv])

m2 <- m[m$year>=1987 & m$year<=1999, ]
for (v in c("x0","x1","x2","x3","x4","x5","d02inc012nontax","d02eitcsim411new","inc012nontax")) m2[[v]] <- m2[[v]]*10

f3 <- d02mathread ~ d02inc012nontax + x0 + x1 + x2 + x3 + x4 + x5 + male + yrsbirth + ddd1 + ddd3 + black + hispanic |
                    x0 + x1 + x2 + x3 + x4 + x5 + male + yrsbirth + ddd1 + ddd3 + black + hispanic + d02eitcsim411new
fit3 <- iv_robust(f3, data = m2[m2$esamp0, ], clusters = momid, se_type = "stata")
b <- fit3$coefficients["d02inc012nontax"]; se <- fit3$std.error["d02inc012nontax"]
zval <- b/se
cat(sprintf("IV coef (Current Income, $1,000s)=%.6f  se=%.6f  z=%.6f  n=%d\n", b, se, zval, fit3$nobs))

r <- tanh(abs(zval)*sqrt(1/(fit3$nobs-3)))
dd <- 2*r/sqrt(1-r^2) * sign(zval)
cat(sprintf("COHENS_D %.4f\n", dd))
cat(sprintf("STAT_INFO z %.6f df=%.1f n=%d\n", zval, NA_real_, fit3$nobs))
