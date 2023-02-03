# GaiaStarClassifier
Repository for my final project in the computer engineering degree: research on AI methods for star classification for the data gathered with the Gaia space observatory.


# Notes
- Genetic algorithm has been attempted, but the results were not better than ANN.
- ANN parametrization thorug ANN feed-forward using: spectral flux, Fourier transform, and wavelet decomposition.
  - Spectral flux: Measure of how quickly the power scpectrum changes over time.
  - Fourier tranform: Converts a signal from the time domain to the frequency domain.
  - Wavelet decomposition: Decomposes a signal into a set of wavelets.
- Main atmospheric parameters:
  - Teff: Effective temperature of the star.
  - logg: Surface gravity of the star.
  - [Fe/H]: Metallicity of the star.
  - [a/Fe]: Abundance of alpha elements (O, Mg, Si, Ca, Ti, Cr, Mn, Fe, Co, Ni) with respect to iron.