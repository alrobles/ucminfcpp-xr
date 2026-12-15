\name{ucminf_xptr}
\alias{ucminf_xptr}
\alias{make_rosenbrock_nd_xptr}
\alias{make_ecodemo_sdm_xptr}
\title{Optimize Compiled Rust Objectives via External Pointer}
\description{
Calls UCMINF directly against a compiled Rust objective external pointer,
plus built-in benchmark objective constructors.
}
\usage{
ucminf_xptr(par, xptr, control = list(), hessian = 0)

make_rosenbrock_nd_xptr(n)

make_ecodemo_sdm_xptr(X, y, l2 = 0.001)
}
\arguments{
  \item{par}{Numeric starting vector.}
  \item{xptr}{External pointer created by \code{make_rosenbrock_nd_xptr} or \code{make_ecodemo_sdm_xptr}.}
  \item{control}{Control list or \code{ucminf_control} object.}
  \item{hessian}{Integer controlling Hessian output (\code{0}, \code{2}, or \code{3}).}
  \item{n}{Problem dimension (\code{>= 2}).}
  \item{X}{Numeric matrix of environmental covariates (\code{N x P}).}
  \item{y}{Numeric vector of binary/count presence responses (length \code{N}).}
  \item{l2}{L2 regularization penalty weight.}
}
\value{
For \code{ucminf_xptr}, a \code{"ucminf"} object. For constructors, an external pointer.
}
\examples{
xp <- make_rosenbrock_nd_xptr(4L)
ucminf_xptr(rep(-1.2, 4), xp)
}
