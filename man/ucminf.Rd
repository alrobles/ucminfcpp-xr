\name{ucminf}
\alias{ucminf}
\alias{ucminf_control}
\alias{print.ucminf}
\title{General-Purpose Unconstrained Non-Linear Optimization (Rust)}
\description{
Pure zero-dependency Rust implementation of the UCMINF quasi-Newton BFGS
optimizer with Wolfe soft line search and trust-region radius control.
}
\usage{
ucminf(par, fn = NULL, gr = NULL, ..., fdfun = NULL, control = list(), hessian = 0)

ucminf_control(trace = 0, grtol = 1e-6, xtol = 1e-12, stepmax = 1,
               maxeval = 500L, grad = "forward",
               gradstep = c(1e-6, 1e-8), invhessian.lt = NULL)

\method{print}{ucminf}(x, digits = max(3L, getOption("digits") - 3L), ...)
}
\arguments{
  \item{par}{Numeric vector of initial parameter estimates.}
  \item{fn}{Objective function returning a scalar numeric value.}
  \item{gr}{Optional gradient function; finite differences used when \code{NULL}.}
  \item{...}{Additional arguments forwarded to \code{fn} and \code{gr}.}
  \item{fdfun}{Optional combined objective+gradient function returning \code{list(f = ..., g = ...)}.}
  \item{control}{Control list or \code{ucminf_control} object.}
  \item{hessian}{Integer controlling Hessian output (\code{0}, \code{2}, or \code{3}).}
  \item{trace}{Integer trace level.}
  \item{grtol}{Gradient infinity-norm tolerance.}
  \item{xtol}{Step tolerance.}
  \item{stepmax}{Initial trust-region radius.}
  \item{maxeval}{Maximum function/gradient evaluations.}
  \item{grad}{Finite-difference method: \code{"forward"} or \code{"central"}.}
  \item{gradstep}{Length-2 numeric step vector.}
  \item{invhessian.lt}{Optional packed lower triangle of initial inverse Hessian.}
  \item{x}{A \code{ucminf} object.}
  \item{digits}{Number of significant digits to print.}
}
\value{
An object of class \code{"ucminf"} containing \code{par}, \code{value},
\code{convergence}, \code{message}, \code{invhessian.lt}, and \code{info}.
}
\examples{
fR <- function(x) (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
gR <- function(x) c(-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]),
                    200 * (x[2] - x[1]^2))
ucminf(c(-1.2, 1), fR, gR)
}
