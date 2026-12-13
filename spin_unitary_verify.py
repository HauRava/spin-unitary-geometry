#!/usr/bin/env python3
"""Reproduce the finite algebraic and Fourier-block checks for the two papers.

Run: python3 spin_unitary_verify.py --output spin_unitary_verification_results.json
Requires Python >=3.10 and NumPy. No network, random numbers, fitting, or scans
used as continuum proofs. The preprints give the analytic arguments.
"""
from __future__ import annotations
import argparse
from collections import Counter
from fractions import Fraction as Q
import hashlib
import itertools as it
import json
import math
from pathlib import Path
import platform
import sys
import numpy as np


# Exact Laurent polynomials, allowing the n^-1 and k^-1 curvature coefficients.
VARS = ('r', 'n', 'k', 'x', 'p1', 't2', 't3', 'c2', 'q')
ZERO = (0,) * len(VARS)


class P:
    def __init__(self, terms=0):
        if not isinstance(terms, dict):
            terms = {ZERO: Q(terms)}
        self.d = {e: Q(c) for e, c in terms.items() if c}

    @staticmethod
    def var(name, power=1):
        e = list(ZERO)
        e[VARS.index(name)] = power
        return P({tuple(e): 1})

    def __add__(self, other):
        other = other if isinstance(other, P) else P(other)
        d = self.d.copy()
        for e, c in other.d.items():
            d[e] = d.get(e, 0) + c
        return P(d)

    __radd__ = __add__

    def __neg__(self):
        return P({e: -c for e, c in self.d.items()})

    def __sub__(self, other):
        return self + (-other if isinstance(other, P) else -Q(other))

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = other if isinstance(other, P) else P(other)
        d = {}
        for e, c in self.d.items():
            for f, b in other.d.items():
                g = tuple(a + z for a, z in zip(e, f))
                d[g] = d.get(g, 0) + c * b
        return P(d)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (1 / Q(other))

    def __pow__(self, degree):
        assert degree >= 0
        out = P(1)
        for _ in range(degree):
            out = out * self
        return out

    def __eq__(self, other):
        return self.d == (other.d if isinstance(other, P) else P(other).d)

    def show(self):
        return [{'powers': {v: a for v, a in zip(VARS, e) if a},
                 'coefficient': str(c)} for e, c in sorted(self.d.items())]


def rank(a):
    a = [[Q(x) for x in row] for row in a]
    if not a:
        return 0
    pivot = 0
    for col in range(len(a[0])):
        row = next((j for j in range(pivot, len(a)) if a[j][col]), None)
        if row is None:
            continue
        a[pivot], a[row] = a[row], a[pivot]
        den = a[pivot][col]
        a[pivot] = [v / den for v in a[pivot]]
        for j in range(len(a)):
            if j != pivot:
                fac = a[j][col]
                a[j] = [v - fac * w for v, w in zip(a[j], a[pivot])]
        pivot += 1
        if pivot == len(a):
            break
    return pivot


def cmul(a, b):
    """Exact product of ordered Clifford basis blades; c_i^2=-1."""
    swaps = sum((b & ((1 << i) - 1)).bit_count()
                for i in range(a.bit_length()) if a & (1 << i))
    return a ^ b, (-1) ** (swaps + (a & b).bit_count())


def cword(indices):
    blade, sign = 0, 1
    for i in indices:
        blade, s = cmul(blade, 1 << i)
        sign *= s
    return blade, sign


def exact_curvature_check():
    """Check the whole 20-dimensional algebraic curvature space in dimension 4.

    Convention R_abcd=<R(e_a,e_b)e_c,e_d>, positive sphere R_abba=1.
    Symmetric-form Kulkarni-Nomizu products span this space. Their span rank
    is computed below, and each generator is checked, with rational arithmetic.
    This is a finite-dimensional algebra identity, not a sample of metrics.
    """
    m = 4
    sb = []
    for i in range(m):
        for j in range(i, m):
            a = [[0] * m for _ in range(m)]
            a[i][j] = a[j][i] = 1
            sb.append(a)
    vectors = []
    for aidx, A in enumerate(sb):
        for B in sb[aidx:]:
            def R(a, b, c, d):
                return (A[a][d]*B[b][c] + A[b][c]*B[a][d]
                        - A[a][c]*B[b][d] - A[b][d]*B[a][c])
            terms = Counter()
            vector = []
            for a, b, c, d in it.product(range(m), repeat=4):
                value = R(a, b, c, d)
                assert value == -R(b, a, c, d) == -R(a, b, d, c)
                assert value == R(c, d, a, b)
                assert value + R(b, c, a, d) + R(c, a, b, d) == 0
                blade, sign = cword((a, b, c, d))
                terms[blade] += Q(value * sign, 8)
                vector.append(value)
            scalar = sum(R(a, b, b, a) for a, b in it.product(range(m), repeat=2))
            assert {b: c for b, c in terms.items() if c} == ({0: Q(scalar, 4)} if scalar else {})
            vectors.append(vector)
    dim = rank(vectors)
    assert dim == 20
    return {'dimension': m, 'generators': len(vectors), 'span_rank': dim,
            'result': 'Clifford curvature contraction equals scalar curvature/4 exactly'}


def exact_polynomials():
    r,n,k,x,p,t2,t3,c2,q = (P.var(v) for v in VARS)
    s = x * P.var('n', -1) * P.var('k', -1)
    traces = {0:n, 1:P(0), 2:t2, 3:t3}
    def trace_power(degree):
        return sum(math.comb(degree,j) * s**(degree-j) * traces[j]
                   for j in range(degree+1))
    a4 = trace_power(2)/2 - n*p/24
    a6 = trace_power(3)/6 - p*trace_power(1)/24
    assert a4 == t2/2 + x*x*P.var('n',-1)*P.var('k',-2)/2 - n*p/24
    assert a6 == t3/6 + x*t2*P.var('n',-1)*P.var('k',-1)/2 + x**3*P.var('n',-2)*P.var('k',-3)/6 - p*x*P.var('k',-1)/24
    nr = 2*r+1
    odd4 = nr*x*x/8 - r*x*x/2 + (r*r*x*x-2*c2)/2 - nr*p/24
    assert odd4 == (nr*nr-3*nr+3)*x*x/8-c2-nr*p/24
    jl = x*x/8-p/24
    assert odd4 == nr*jl + r*(r-1)*x*x/2-c2
    extra4 = (-x/2)**2/2-p/24
    assert extra4 == jl
    assert a4+n*p/24 == trace_power(2)/2
    old6 = t3/6-p*x/48
    stabilized6 = (t3-(x/2)**3)/6
    extra6 = (-x/2)**3/6 + (-p/24)*(-x/2)
    assert stabilized6-old6 == extra6 == (p*x-x**3)/48
    # RR for O(q) versus the spin-c line with flux q+3/2, as polynomials.
    rr = 1+Q(3,2)*q+q*q/2
    spin_index = (q+Q(3,2))**2/2-Q(1,8)
    assert rr == spin_index == (q+1)*(q+2)/2
    qfirst = Q(1,2)-r
    sum_squares = qfirst*qfirst + 2*r/4
    assert sum_squares == (nr*nr-3*nr+3)/4
    index = sum_squares/2-nr/8
    assert index == r*(r-1)/2
    assert sum_squares+Q(1,4) == (nr*nr-3*nr+4)/4
    return {'index_degree_4': a4.show(), 'anomaly_degree_6': a6.show(),
            'odd_integral_regrouping': True, 'stabilization_index_4': extra4.show(),
            'action_index_identity': True,
            'stabilization_anomaly_difference': extra6.show(),
            'cp2_index_as_polynomial_in_r': index.show(),
            'cp2_sum_squared_fluxes': sum_squares.show(),
            'rr_spin_c_equality': True}


def cech_check():
    cases = []
    for mask in range(8):
        N = {j for j in range(3) if mask & (1 << j)}
        bases = [[I for I in it.combinations(range(3), p+1) if N.issubset(I)] for p in range(3)]
        ds = []
        for p in range(2):
            ds.append([[sum((-1)**j for j in range(len(J)) if J[:j]+J[j+1:] == I)
                        for I in bases[p]] for J in bases[p+1]])
        r0,r1 = (rank(d) for d in ds)
        for row in ds[1]:
            for j in range(len(bases[0])):
                assert sum(row[t]*ds[0][t][j] for t in range(len(bases[1]))) == 0
        h = [len(bases[0])-r0, len(bases[1])-r0-r1, len(bases[2])-r1]
        want = [1,0,0] if not N else ([0,0,1] if len(N)==3 else [0,0,0])
        assert h == want
        cases.append({'negative_indices':sorted(N), 'complex_dimensions':list(map(len,bases)), 'cohomology':h})
    comparisons = []
    for k in range(-10,9):
        deg = k if k >= 0 else -k-3
        count = sum(1 for a in range(max(0,deg+1)) for b in range(deg-a+1)) if deg>=0 else 0
        h0 = count if k>=0 else 0
        h2 = count if k<=-3 else 0
        rr = Q((k+1)*(k+2),2)
        assert h0+h2 == rr
        comparisons.append({'k':k,'h0':h0,'h1':0,'h2':h2,'rr_index':int(rr)})
    return {'all_negative_support_patterns':cases, 'integer_degree_regression':comparisons,
            'scope':'All 8 support patterns exact; integer degree list is regression only, not the general proof.'}


def cp2_rank_checks():
    rows = []
    for n in (1,3,5,7,9,11):
        r = (n-1)//2
        fluxes = [Q(1,2)-r]+[Q(1,2)]*(2*r)
        assert sum(fluxes) == Q(1,2)
        index = sum(q*q/2-Q(1,8) for q in fluxes)
        count = r*(r-1)//2 if r>=1 else 0
        assert index == count
        ext = fluxes + [Q(-1,2)]
        assert sum(ext)==0
        assert sum(q*q/2-Q(1,8) for q in ext)==count
        rows.append({'n':n,'role':'discovery/baseline' if n<=5 else 'confirmation',
                     'index':int(index),'central_period':str(Q(1,2*n)),
                     'action_in_units_pi2_over_g2':str(2*sum(q*q for q in fluxes)),
                     'extended_rank':n+1,'extended_index':int(index),
                     'extended_action_in_units_pi2_over_g2':str(2*sum(q*q for q in ext))})
    return rows


def fock_check():
    counts = Counter()
    weight_counts = Counter()
    for mask in range(32):
        p = mask.bit_count()
        degV = (mask & 15).bit_count()
        counts[(p%2,degV%2)] += 1
        weight_counts[str(Q(2*p-5,2))] += 1
    assert all(counts[key]==8 for key in it.product(range(2),repeat=2))
    return {'half_spin_and_U4_central_parity':{f'half_{h}_parity_{p}':v for (h,p),v in sorted(counts.items())},
            'internal_U5_scalar_weights':dict(sorted(weight_counts.items()))}


def numeric_fourier_checks():
    eye = np.eye(2,dtype=complex)
    s1 = np.array([[0,1],[1,0]],dtype=complex)
    s2 = np.array([[0,-1j],[1j,0]],dtype=complex)
    s3 = np.diag([1,-1]).astype(complex)
    gamma = [np.kron(s1,eye),np.kron(s2,eye),np.kron(s3,s1),np.kron(s3,s2)]
    cliff = [1j*a for a in gamma]
    identity = np.eye(4)
    max_clifford_residual = max(np.linalg.norm(cliff[a]@cliff[b]+cliff[b]@cliff[a]+(2*identity if a==b else 0))
                                for a,b in it.product(range(4),repeat=2))
    assert max_clifford_residual < 1e-13
    length = np.array([1.0,1.3,1.7,2.1])
    cases = [([0,0,0,0],[0,0,0,0]), ([0,0,0,0],[.5,0,0,0]),
             ([1,-2,0,3],[.13,.27,.41,.07]), ([-2,1,3,-1],[.37,.11,.23,.43])]
    spectra=[]
    for j,(mode,beta) in enumerate(cases):
        mom = 2*math.pi*(np.array(mode)+np.array(beta))/length
        D = sum(1j*c*p for c,p in zip(cliff,mom))
        expected = np.array([-1,-1,1,1])*np.linalg.norm(mom)
        residual = float(np.max(np.abs(np.linalg.eigvalsh(D)-expected)))
        assert residual < 1e-12
        spectra.append({'role':'baseline' if j<2 else 'confirmation','mode':mode,'beta':beta,
                        'lengths':length.tolist(),'max_eigenvalue_error':residual})
    # A constant abelian connection perturbation gives an exact Fourier block.
    mom = np.array([.3,-.7,.2,.9])
    a = np.array([.17,.23,-.31,.11])
    D = sum(1j*c*p for c,p in zip(cliff,mom))
    V = sum(c*(1j*b) for c,b in zip(cliff,a))
    assert np.linalg.norm(V-V.conj().T)<1e-13
    z=.7+1.3j
    def resolvent(t):
        return np.linalg.inv(D+t*V-z*identity)
    R=resolvent(0)
    deriv=-R@V@R
    errors=[]
    for h in (.2,.1,.05,.025,.0125):
        approx=(resolvent(h)-resolvent(-h))/(2*h)
        errors.append({'h':h,'spectral_norm_error':float(np.linalg.norm(approx-deriv,2))})
    ratios=[errors[j]['spectral_norm_error']/errors[j+1]['spectral_norm_error'] for j in range(len(errors)-1)]
    assert all(3.8<v<4.2 for v in ratios)
    bound=float(np.linalg.norm(V,2)/z.imag**2)
    actual=float(np.linalg.norm(deriv,2))
    assert actual<=bound*(1+1e-13)
    return {'arithmetic':'NumPy complex128/float64','machine_epsilon':float(np.finfo(float).eps),
            'clifford_residual':max_clifford_residual,'spectra':spectra,
            'resolvent':{'momentum':mom.tolist(),'perturbation':a.tolist(),'z':[z.real,z.imag],
                         'derivative_norm':actual,'bound':bound,'errors':errors,'halving_ratios':ratios},
            'scope':'Exact Fourier-block matrices; not a discretization of the CP2 operator or a PDE proof.'}


def chiral_current_and_threshold_checks():
    """Check the current on a spanning gauge one-form basis, and an edge case.

    These matrices have Gaussian integer/dyadic entries, exactly represented
    by complex128. Zero-block tests use equality, not a tolerance.
    The rectangular threshold example is rational and is not a PDE model.
    """
    eye=np.eye(2,dtype=complex)
    s1=np.array([[0,1],[1,0]],dtype=complex)
    s2=np.array([[0,-1j],[1j,0]],dtype=complex)
    s3=np.diag([1,-1]).astype(complex)
    gamma=[np.kron(s1,eye),np.kron(s2,eye),np.kron(s3,s1),np.kron(s3,s2)]
    c=[1j*g for g in gamma]
    chirality=-c[0]@c[1]@c[2]@c[3]
    assert np.array_equal(chirality@chirality,np.eye(4))
    rows=[]
    for n in (1,2,3,5,6):
        basis=[]
        for i in range(n):
            a=np.zeros((n,n),complex); a[i,i]=1j; basis.append(a)
        for i in range(n):
            for j in range(i+1,n):
                a=np.zeros((n,n),complex); a[i,j]=1; a[j,i]=-1; basis.append(a)
                a=np.zeros((n,n),complex); a[i,j]=a[j,i]=1j; basis.append(a)
        assert len(basis)==n*n
        G=np.kron(chirality,np.eye(n))
        Pp=(np.eye(4*n)+G)/2; Pm=(np.eye(4*n)-G)/2
        zero=np.zeros((4*n,4*n))
        for cj,T in it.product(c,basis):
            V=np.kron(cj,T)
            assert np.array_equal(V,V.conj().T)
            assert np.array_equal(G@V+V@G,zero)
            assert np.array_equal(Pp@V@Pp,zero)
            assert np.array_equal(Pm@V@Pm,zero)
        rows.append({'rank':n,'gauge_basis_size':n*n,'one_form_basis_size':4*n*n})
    V=1j*c[0]
    psi=np.array([1,0,-1,0],dtype=complex)
    value=np.vdot(psi,V@psi).real/np.vdot(psi,psi).real
    assert value==1
    thresholds=[]
    for t in (Q(-1),Q(0),Q(1),Q(3,2),Q(2),Q(5,2),Q(3)):
        matrix=[[2-t,0,0],[0,3,0]]
        matrix_rank=rank(matrix)
        kp,km=3-matrix_rank,2-matrix_rank
        assert kp-km==1
        if abs(t)<2: assert (kp,km)==(1,0)
        if t==2: assert (kp,km)==(2,1)
        thresholds.append({'t':str(t),'kernel_plus':kp,'kernel_minus':km,'index':kp-km})
    return {'one_form_basis':rows,'total_matrices':sum(a['one_form_basis_size'] for a in rows),
            'diagonal_chiral_blocks':'exactly zero','mixed_chirality_current_per_norm_squared':value,
            'threshold_model':{'delta':2,'perturbation_norm':1,'cases':thresholds},
            'scope':'Finite Clifford/current identity and strict-threshold counterexample; this finite rectangular model does not measure the CP2 spectral gap.'}


def rank_divisor_checks():
    """Exterior powers give upper bounds; Weyl dimensions are an independent test."""
    lattice = []
    for n in range(1, 129):
        target = n & -n
        dims = [math.comb(n, j) for j in range(1, n+1, 2)]
        assert math.gcd(*dims) == target
        lattice.append([n, target])
    rows = []
    for n in range(1, 11):
        num = 0
        for vals in it.combinations_with_replacement(range(4), n):
            lam = tuple(reversed(vals))
            if sum(lam) % 2 == 0:
                continue
            dim = math.prod(Q(lam[i]-lam[j]+j-i,j-i)
                            for i in range(n) for j in range(i+1,n))
            assert dim.denominator == 1 and dim.numerator % (n & -n) == 0
            num += 1
        rows.append({'n':n,'odd_polynomial_highest_weights':num})
    # Reachability is finite here, not an existence claim about all representations.
    reach = {0}
    for a in range(121):
        if a in reach:
            reach.update(x for x in (a+6, a+20) if x <= 120)
    assert all(x in reach for x in range(36,121,2)) and 34 not in reach
    return {'odd_exterior_gcd_n_and_value':lattice,'weyl_dimension_rows':rows,
            'weyl_input':'all partitions of at most n parts, each between 0 and 3; odd sum',
            'rank6_generators':[6,20],'rank6_first_eventually_even_for_these_generators':36,
            'rank6_test_endpoint':120,'scope':'Weyl test is finite; theorem and cofiniteness have analytic proofs.'}


def inverse_reduction_checks():
    # A line of Chern class j h contributes the Euler characteristic of O(j-1)
    # for the auxiliary determinant H. Count end cohomology via monomials,
    # separately from intersecting the square of the determinant class.
    def cp_line_euler(k):
        degree = k if k >= 0 else -k-3
        return sum(1 for a in range(degree+1) for b in range(degree-a+1))
    rows = []
    weights = [-2,0,0,0,0,-1]
    assert sum(weights) == -3
    total = sum(cp_line_euler(b-1) for b in weights)
    assert total == 1
    for j in range(-8,9):
        removed = cp_line_euler(j-1)
        inc = Q((1+2*j)**2-1,8)
        assert removed == inc and total-removed == 1-Q(j*(j+1),2)
        for v in range(-3,4):
            # Under t -> t tensor O(v), B and T tensor O(-v).
            assert (1+2*v)+2*(j-v)==1+2*j
            assert sum(b-v for b in weights) == -3*(1+2*v)
        rows.append({'line_degree':j, 'odd_source_index':total-removed,
                     'parallel_line_in_fixed_connection':j in weights})
    counts=Counter(weights)
    assert sorted(counts.items())==[(-2,1),(-1,1),(0,4)]
    split_tests=0
    for a,b,t in it.product(range(-4,5),repeat=3):
        obstruction=a*b-t*(a+b)+t*t
        assert obstruction==(a-t)*(b-t)
        assert (obstruction==0)==(t in (a,b))
        split_tests+=1
    return {'cp2_fixed_rank6_index':total,'cp2_input_B_line_degrees':weights,
            'degree_to_parallel_projective_dimension':{str(x):v-1 for x,v in sorted(counts.items())},
            'cp2_rows':rows,'auxiliary_twist_degrees':[-3,3],
            'rank2_split_CP2_root_identity_cases':split_tests,
            'scope':'Tests the index and obstruction polynomials, not existence of smooth sections by sampling.'}


def conjugation_and_gap_checks():
    s1=np.array([[0,1],[1,0]],complex)
    s2=np.array([[0,-1j],[1j,0]],complex)
    s3=np.diag([1,-1]).astype(complex)
    e=np.eye(2)
    c=[1j*v for v in (np.kron(s1,e),np.kron(s2,e),np.kron(s3,s1),np.kron(s3,s2))]
    G=-c[0]@c[1]@c[2]@c[3]
    pminus=(np.eye(4)-G)/2
    cconj=c[0]@c[2]
    same=np.array_equal
    assert same(cconj@cconj.conj(),-np.eye(4)) and same(cconj@G.conj(),G@cconj)
    assert all(same(cconj@v.conj(),v@cconj) for v in c)
    for i,j,k,l,sgn in ((0,1,2,3,1),(0,2,1,3,-1),(0,3,1,2,1)):
        a,b=c[i]@c[j],sgn*c[k]@c[l]
        assert same(a@G,b) and same((a+b)@pminus,np.zeros((4,4)))
        assert np.linalg.matrix_rank((a-b)@pminus)==2
    # Twistor projection on a spinor-valued covector, including its coefficient.
    C=np.hstack(c); P=np.eye(16)-C.conj().T@C/4
    assert same(C@C.conj().T,4*np.eye(4)) and same(P@P,P) and same(P,P.conj().T)
    assert same(C@P,np.zeros((4,16))) and np.linalg.matrix_rank(P)==12
    # Independent affine-chart calculation, with Kähler potential log S/(2 pi),
    # h_{O(-1)}=S and a holomorphic hyperplane section dualized by the metric.
    points=[(Q(0),Q(0)),(Q(1),Q(-2)),(Q(1,2),Q(2,3)),(Q(2,5),Q(-7,11))]
    coeffs=[(1,0,0),(0,1,2),(2,-3,1)]
    ncase=0
    for z in points:
        S=1+sum(x*x for x in z)
        H=[[(int(i==j)*S-z[i]*z[j])/S**2 for j in range(2)] for i in range(2)]
        det=H[0][0]*H[1][1]-H[0][1]*H[1][0]
        inv=[[H[1][1]/det,-H[0][1]/det],[-H[1][0]/det,H[0][0]/det]]
        for coef in coeffs:
            f=coef[0]+sum(a*x for a,x in zip(coef[1:],z)); val=f/S
            lap=Q(0)
            for i,j in it.product(range(2),repeat=2):
                dbar=coef[j+1]/S-f*z[j]/S**2
                ddbar=(-coef[j+1]*z[i]-f*int(i==j))/S**2+2*f*z[j]*z[i]/S**3
                hessian=ddbar+(z[i]/S)*dbar
                lap-=inv[j][i]*hessian
            assert lap==2*val   # Delta''/(2 pi) on v, hence D^2 v = 8 pi v
            ncase+=1
    return {'charge_conjugation_square':-1,'self_dual_generators_kill_negative_chirality':3,
            'twistor_projection_rank':12,'fs_chart':'omega=i partial barpartial log(1+|z|^2)/(2 pi)',
            'affine_points_real_slices':[[str(a),str(b)] for a,b in points],
            'homogeneous_section_coefficients':coeffs,'affine_exact_rational_comparisons':ncase,
            'scalar_curvature_in_pi_units':24,'analytic_squared_gap_in_pi_units':8,
            'scope':'Matrix identities and local chart checks; global lower bound and saturation are proved in the manuscripts.'}

def main():
    if not __debug__:
        raise SystemExit('Run without -O: the verification assertions are required.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('spin_unitary_verification_results.json'))
    args=parser.parse_args()
    result={'schema_version':3,'status':'passed','environment':{'python':sys.version,'platform':platform.platform(),
            'numpy':np.__version__,'randomness':'none; no seed required'},
            'target_rank_divisor':rank_divisor_checks(),'reverse_reductions':inverse_reduction_checks(),
            'conjugation_and_spectral_gap':conjugation_and_gap_checks(),
            'exact_polynomials':exact_polynomials(),'curvature_space':exact_curvature_check(),
            'cech':cech_check(),'cp2_ranks':cp2_rank_checks(),'fock':fock_check(),'fourier_blocks':numeric_fourier_checks(),
            'chiral_current_and_threshold':chiral_current_and_threshold_checks()}
    here=Path(__file__).resolve().parent
    files=[Path(__file__).resolve(),here/'spin_unitary_complete.tex',here/'spin_unitary_compressed_physics.tex']
    result['inputs_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':'passed','result_file':str(args.output.resolve()),
                      'exact_curvature_space_dimension':20,'cech_support_patterns':8,
                      'fock_basis_vectors':32,'cp2_rank_cases':6,
                      'resolvent_halving_ratios':result['fourier_blocks']['resolvent']['halving_ratios']},indent=2))


if __name__=='__main__':
    main()
