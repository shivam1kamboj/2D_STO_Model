import numpy as np

# Fast diagonalization algorithm


def H_matrix_eigens(h, N):
    """Eigenvalues of a block-tridiagonal Toeplitz matrix with N identical
    diagonal blocks A and identical off-diagonal blocks B (open boundaries).

    For h = I_N (x) A + T_N (x) B, where T_N is the N x N tridiagonal matrix of
    ones, the sine-transform eigenvectors of T_N block-diagonalize h. The
    spectrum is the union over k = 1..N of eig(A + 2 cos(k pi / (N + 1)) B).
    This is exact when B commutes with A or, as here, B = J2 * identity.
    """

    row, column = h.shape
    L = int(column // N)  # L is size of block and N is number of rows

    A, B = h[:L, :L], h[:L, L:2 * L]  # Diagonal block A and off-diagonal block B

    Eigen_values = np.empty((row,), complex)  # 1-D array to store eigenvalues
    for i in range(N):
        k = i + 1  # open-chain wavevector index runs over k = 1..N
        Eigen_values[L * i:L + L * i] = np.linalg.eigvals(A + 2 * B * np.cos(k * np.pi / (N + 1)))
    return np.sort(Eigen_values)
