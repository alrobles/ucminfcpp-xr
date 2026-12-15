#include <Rcpp.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <cmath>
#include <vector>
#include "include/ucminf_core.hpp"

using namespace Rcpp;

static ucminf::Control extract_ctrl(int n, const List& control) {
    ucminf::Control ctrl;
    ctrl.grtol   = as<double>(control["grtol"]);
    ctrl.xtol    = as<double>(control["xtol"]);
    ctrl.stepmax = as<double>(control["stepmax"]);
    ctrl.maxeval = as<int>(control["maxeval"]);

    SEXP invh_lt_sexp = control["invhessian_lt"];
    if (invh_lt_sexp != R_NilValue) {
        int nn = n * (n + 1) / 2;
        NumericVector invh_lt = as<NumericVector>(invh_lt_sexp);
        if (invh_lt.size() != nn) {
            Rcpp::stop("invhessian_lt must have length n*(n+1)/2 = %d", nn);
        }
        ctrl.inv_hessian_lt.assign(invh_lt.begin(), invh_lt.end());
    }
    return ctrl;
}

static List pack_result(const ucminf::Result& res, double stepmax) {
    NumericVector x_out(res.x.begin(), res.x.end());
    NumericVector invh_out(res.inv_hessian_lt.begin(), res.inv_hessian_lt.end());
    return List::create(
        Named("par")           = x_out,
        Named("value")         = res.f,
        Named("convergence")   = static_cast<int>(res.status),
        Named("neval")         = res.n_eval,
        Named("maxgradient")   = res.max_gradient,
        Named("laststep")      = res.last_step,
        Named("stepmax")       = stepmax,
        Named("invhessian_lt") = invh_out
    );
}

extern "C" SEXP C_ucminfcpp_xr_fn(SEXP par_sexp, SEXP fn_sexp, SEXP gr_sexp,
                                   SEXP has_gr_sexp, SEXP control_sexp) {
BEGIN_RCPP
    NumericVector par(par_sexp);
    Function fn(fn_sexp);
    Function gr(gr_sexp);
    bool has_gr = as<bool>(has_gr_sexp);
    List control(control_sexp);

    int n = par.size();
    if (n <= 0) Rcpp::stop("par must have length >= 1");

    SEXP gradstep_sexp = control["gradstep"];
    if (Rf_length(gradstep_sexp) < 2) Rcpp::stop("gradstep must have length 2");
    double gradstep_rel = REAL(gradstep_sexp)[0];
    double gradstep_abs = REAL(gradstep_sexp)[1];

    int grad_type = as<int>(control["grad_type"]);
    bool use_fwd = (grad_type == 1);
    double stepmax = as<double>(control["stepmax"]);
    ucminf::Control ctrl = extract_ctrl(n, control);

    NumericVector xr_buf(n);
    NumericVector xr_mut_buf(n);

    auto fdf = [&fn, &gr, &xr_buf, &xr_mut_buf, has_gr, use_fwd,
                gradstep_rel, gradstep_abs, n]
        (const std::vector<double>& xv, std::vector<double>& gv, double& f) {
        std::copy(xv.begin(), xv.end(), xr_buf.begin());
        f = as<double>(fn(xr_buf));
        if (has_gr) {
            NumericVector grval = as<NumericVector>(gr(xr_buf));
            if (grval.size() != n) {
                Rcpp::stop("gradient function must return a numeric vector of length %d", n);
            }
            for (int i = 0; i < n; ++i) gv[i] = grval[i];
        } else {
            std::copy(xv.begin(), xv.end(), xr_mut_buf.begin());
            if (use_fwd) {
                for (int i = 0; i < n; ++i) {
                    double xi = xr_mut_buf[i];
                    double dx = std::abs(xi) * gradstep_rel + gradstep_abs;
                    xr_mut_buf[i] = xi + dx;
                    double f1 = as<double>(fn(xr_mut_buf));
                    gv[i] = (f1 - f) / dx;
                    xr_mut_buf[i] = xi;
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    double xi = xr_mut_buf[i];
                    double dx = std::abs(xi) * gradstep_rel + gradstep_abs;
                    xr_mut_buf[i] = xi + dx;
                    double f1 = as<double>(fn(xr_mut_buf));
                    xr_mut_buf[i] = xi - dx;
                    double f2 = as<double>(fn(xr_mut_buf));
                    gv[i] = (f1 - f2) / (2.0 * dx);
                    xr_mut_buf[i] = xi;
                }
            }
        }
    };

    std::vector<double> x0(par.begin(), par.end());
    ucminf::Result res = ucminf::minimize_direct(std::move(x0), fdf, ctrl);
    return pack_result(res, stepmax);
END_RCPP
}

extern "C" SEXP C_ucminfcpp_xr_fdf(SEXP par_sexp, SEXP fdfun_sexp, SEXP control_sexp) {
BEGIN_RCPP
    NumericVector par(par_sexp);
    Function fdfun(fdfun_sexp);
    List control(control_sexp);

    int n = par.size();
    if (n <= 0) Rcpp::stop("par must have length >= 1");

    double stepmax = as<double>(control["stepmax"]);
    ucminf::Control ctrl = extract_ctrl(n, control);
    NumericVector xr_buf(n);

    auto fdf = [&fdfun, &xr_buf, n]
        (const std::vector<double>& xv, std::vector<double>& gv, double& f) {
        std::copy(xv.begin(), xv.end(), xr_buf.begin());
        List ret = as<List>(fdfun(xr_buf));
        f = as<double>(ret["f"]);
        NumericVector gret = as<NumericVector>(ret["g"]);
        if (gret.size() != n) Rcpp::stop("fdfun must return g of length %d", n);
        for (int i = 0; i < n; ++i) gv[i] = gret[i];
    };

    std::vector<double> x0(par.begin(), par.end());
    ucminf::Result res = ucminf::minimize_direct(std::move(x0), fdf, ctrl);
    return pack_result(res, stepmax);
END_RCPP
}

extern "C" SEXP C_ucminfcpp_xr_xptr(SEXP par_sexp, SEXP xptr_sexp, SEXP control_sexp) {
BEGIN_RCPP
    Rcpp::XPtr<ucminf::ObjFun> ptr(xptr_sexp);
    ucminf::ObjFun& fdf_ref = *ptr;
    NumericVector par(par_sexp);
    List control(control_sexp);

    int n = par.size();
    if (n <= 0) Rcpp::stop("par must have length >= 1");

    double stepmax = as<double>(control["stepmax"]);
    ucminf::Control ctrl = extract_ctrl(n, control);
    std::vector<double> x0(par.begin(), par.end());
    ucminf::Result res = ucminf::minimize_direct(std::move(x0), fdf_ref, ctrl);
    return pack_result(res, stepmax);
END_RCPP
}

extern "C" SEXP C_ucminfcpp_xr_make_rosenbrock_nd(SEXP n_sexp) {
BEGIN_RCPP
    int d = as<int>(n_sexp);
    if (d < 2) Rcpp::stop("n must be >= 2");
    auto* obj = new ucminf::ObjFun([d](const std::vector<double>& x, std::vector<double>& g, double& f) {
        std::fill(g.begin(), g.end(), 0.0);
        f = 0.0;
        for (int i = 0; i < d - 1; ++i) {
            double xi = x[i];
            double xnext = x[i + 1];
            double t1 = xnext - xi * xi;
            double t2 = 1.0 - xi;
            f += 100.0 * t1 * t1 + t2 * t2;
            g[i] += -400.0 * xi * t1 - 2.0 * t2;
            g[i + 1] += 200.0 * t1;
        }
    });
    return Rcpp::XPtr<ucminf::ObjFun>(obj, true);
END_RCPP
}

extern "C" SEXP C_ucminfcpp_xr_make_ecodemo_sdm(SEXP env_sexp, SEXP y_sexp, SEXP l2_sexp) {
BEGIN_RCPP
    NumericMatrix X(env_sexp);
    NumericVector y(y_sexp);
    double l2_reg = as<double>(l2_sexp);
    int n_sites = X.nrow();
    int p = X.ncol();
    if (y.size() != n_sites) Rcpp::stop("length(y) must match nrow(X)");

    std::vector<double> env_copy(X.begin(), X.end());
    std::vector<double> y_copy(y.begin(), y.end());

    auto* obj = new ucminf::ObjFun([env_copy = std::move(env_copy),
                                    y_copy = std::move(y_copy),
                                    n_sites, p, l2_reg]
        (const std::vector<double>& x, std::vector<double>& g, double& f) {
        int d = static_cast<int>(x.size());
        std::fill(g.begin(), g.end(), 0.0);
        double b0 = x[0];
        int lin_off = 1;
        int quad_off = 1 + p;
        int inter_off = 1 + 2 * p;
        double nll = 0.0;

        for (int i = 0; i < n_sites; ++i) {
            double eta = b0;
            for (int j = 0; j < p; ++j) {
                double e_ij = env_copy[static_cast<size_t>(j) * n_sites + i];
                eta += x[lin_off + j] * e_ij + x[quad_off + j] * e_ij * e_ij;
            }
            int idx = inter_off;
            for (int j = 0; j < p; ++j) {
                double e_ij = env_copy[static_cast<size_t>(j) * n_sites + i];
                for (int k = j + 1; k < p; ++k) {
                    double e_ik = env_copy[static_cast<size_t>(k) * n_sites + i];
                    eta += x[idx++] * e_ij * e_ik;
                }
            }

            double softplus, prob;
            if (eta >= 0.0) {
                double em = std::exp(-eta);
                softplus = eta + std::log1p(em);
                prob = 1.0 / (1.0 + em);
            } else {
                double ep = std::exp(eta);
                softplus = std::log1p(ep);
                prob = ep / (1.0 + ep);
            }

            double yi = y_copy[i];
            nll += softplus - yi * eta;
            double d_eta = prob - yi;
            g[0] += d_eta;
            for (int j = 0; j < p; ++j) {
                double e_ij = env_copy[static_cast<size_t>(j) * n_sites + i];
                g[lin_off + j] += d_eta * e_ij;
                g[quad_off + j] += d_eta * e_ij * e_ij;
            }
            int idx_g = inter_off;
            for (int j = 0; j < p; ++j) {
                double e_ij = env_copy[static_cast<size_t>(j) * n_sites + i];
                for (int k = j + 1; k < p; ++k) {
                    double e_ik = env_copy[static_cast<size_t>(k) * n_sites + i];
                    g[idx_g++] += d_eta * e_ij * e_ik;
                }
            }
        }

        double inv_n = 1.0 / static_cast<double>(n_sites);
        nll *= inv_n;
        for (int j = 0; j < d; ++j) {
            nll += 0.5 * l2_reg * x[j] * x[j];
            g[j] = g[j] * inv_n + l2_reg * x[j];
        }
        f = nll;
    });
    return Rcpp::XPtr<ucminf::ObjFun>(obj, true);
END_RCPP
}

static const R_CallMethodDef CallEntries[] = {
    {"C_ucminfcpp_xr_fn", (DL_FUNC)&C_ucminfcpp_xr_fn, 5},
    {"C_ucminfcpp_xr_fdf", (DL_FUNC)&C_ucminfcpp_xr_fdf, 3},
    {"C_ucminfcpp_xr_xptr", (DL_FUNC)&C_ucminfcpp_xr_xptr, 3},
    {"C_ucminfcpp_xr_make_rosenbrock_nd", (DL_FUNC)&C_ucminfcpp_xr_make_rosenbrock_nd, 1},
    {"C_ucminfcpp_xr_make_ecodemo_sdm", (DL_FUNC)&C_ucminfcpp_xr_make_ecodemo_sdm, 3},
    {NULL, NULL, 0}
};

extern "C" void attribute_visible R_init_ucminfcpp_xr(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
