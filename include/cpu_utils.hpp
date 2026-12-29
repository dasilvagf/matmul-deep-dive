#pragma once

#include <random>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>

// The same seed always produces the same matrices
inline void GenerateUniformDistributedElements(float* hostA, float* hostB, uint64_t size, float range_min, float range_max, uint32_t seed)
{
	/*
								Pseudo random number generator
	*/
	std::mt19937 gen(seed);
	std::uniform_real_distribution<float> dis(range_min, range_max);

	/*
								Fill Matrix
	*/
	auto num_elements = size * size;
	std::generate(hostA, hostA + num_elements, [&]() { return dis(gen); });
	std::generate(hostB, hostB + num_elements, [&]() { return dis(gen); });
}

inline void DumpMatrixDataToDisk(const float* matrix, size_t matrix_bytes, const std::string& filename)
{
	std::ofstream file(filename, std::ios::binary);
	if (file)
	{
		file.write(reinterpret_cast<const char*>(matrix), matrix_bytes);
		file.close();
	}
}

// Returns false if the file is missing or holds less than matrix_bytes
inline bool LoadMatrixDataFromDisk(float* matrix, size_t matrix_bytes, const std::string& filename)
{
	std::ifstream file(filename, std::ios::binary);
	if (!file)
	{
		std::cerr << "CRITICAL ERROR: Input file " << filename << " could not be read!\n";
		return false;
	}

	file.read(reinterpret_cast<char*>(matrix), static_cast<std::streamsize>(matrix_bytes));

	const auto bytes_read = static_cast<size_t>(file.gcount());
	if (bytes_read != matrix_bytes)
	{
		std::cerr << "CRITICAL ERROR: Input file " << filename << " is too small! Read " << bytes_read << " of " << matrix_bytes << " bytes\n";
		return false;
	}

	return true;
}

// Checks random elements, plus the whole last row and last column (where tiling bugs usually show up).
// The same seed always checks the same elements.
inline bool ValidateMatrixUniform(const float* hostA, const float* hostB, const float* hostC, uint64_t size, uint32_t sample_size, uint32_t seed)
{
	if (size == 0u)
		return true;

	// Relative tolerance of 0.1%. NaN and Inf never match.
	const auto matches = [](float reference, float actual) {
		const float tolerance = std::max(std::abs(reference), std::abs(actual)) * 0.001f;
		return std::isfinite(actual) && std::abs(reference - actual) <= tolerance;
	};

	/*
							Sample the Matrix
	*/
	std::mt19937 gen(seed);
	std::uniform_int_distribution<uint64_t> dis(0u, size - 1u); // both ends included

	for (auto s = 0u; s < sample_size; ++s) {

		// Random point 
		const uint64_t i = dis(gen);
		const uint64_t j = dis(gen);

		// Dot product
		float reference = 0.0f;
		for (uint64_t k = 0u; k < size; ++k) {
			reference += hostA[i * size + k] * hostB[k * size + j];
		}

		if (!matches(reference, hostC[i * size + j]))
			return false;
	}

	/*
							Check the edges
	*/
	const uint64_t last = size - 1u;

	// Last row: accumulate whole rows of B, so memory is read in order
	std::vector<float> last_row(size, 0.0f);
	for (uint64_t k = 0u; k < size; ++k) {
		const float a = hostA[last * size + k];
		for (uint64_t j = 0u; j < size; ++j) {
			last_row[j] += a * hostB[k * size + j];
		}
	}

	for (uint64_t j = 0u; j < size; ++j) {
		if (!matches(last_row[j], hostC[last * size + j]))
			return false;
	}

	// Last column: copy the column of B once, so every dot product reads memory in order
	std::vector<float> b_column(size);
	for (uint64_t k = 0u; k < size; ++k) {
		b_column[k] = hostB[k * size + last];
	}

	for (uint64_t i = 0u; i < size; ++i) {
		float reference = 0.0f;
		for (uint64_t k = 0u; k < size; ++k) {
			reference += hostA[i * size + k] * b_column[k];
		}

		if (!matches(reference, hostC[i * size + last]))
			return false;
	}

	return true;
}

inline bool ValidateMatrixStratified(const float* hostA, const float* hostB, const float* hostC, uint64_t size, uint32_t strata_size)
{

	return true;
}
