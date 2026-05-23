#include <boost/multiprecision/cpp_int.hpp>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

using boost::multiprecision::cpp_int;
using boost::multiprecision::msb;

volatile std::sig_atomic_t running = 1;

void handle_sigint(int)
{
    running = 0;
}

struct BSResult
{
    cpp_int P;
    cpp_int Q;
    cpp_int T;
};

static const std::uint64_t A = 13591409ULL;
static const std::uint64_t B = 545140134ULL;

// 640320^3 / 24
static const std::uint64_t C3_OVER_24 = 10939058860032000ULL;

cpp_int pow_uint(cpp_int base, std::uint64_t exponent)
{
    cpp_int result = 1;

    while (exponent > 0)
    {
        if (exponent & 1)
            result *= base;

        base *= base;
        exponent >>= 1;
    }

    return result;
}

cpp_int integer_sqrt(const cpp_int& n)
{
    if (n <= 0)
        return 0;

    cpp_int x = cpp_int(1) << ((msb(n) + 2) / 2);

    while (true)
    {
        cpp_int y = (x + n / x) >> 1;

        if (y >= x)
            return x;

        x = y;
    }
}

BSResult binary_split(
    std::uint64_t a,
    std::uint64_t b,
    unsigned depth,
    unsigned max_parallel_depth,
    std::uint64_t min_parallel_terms
)
{
    if (b - a == 1)
    {
        BSResult res;

        if (a == 0)
        {
            res.P = 1;
            res.Q = 1;
            res.T = A;
        }
        else
        {
            cpp_int k = a;

            res.P = (6 * k - 5) * (2 * k - 1) * (6 * k - 1);
            res.Q = k * k * k * C3_OVER_24;
            res.T = res.P * (A + B * k);

            if (a & 1)
                res.T = -res.T;
        }

        return res;
    }

    std::uint64_t m = (a + b) / 2;

    BSResult left;
    BSResult right;

    bool parallel =
        depth < max_parallel_depth &&
        (b - a) >= min_parallel_terms;

    if (parallel)
    {
        std::future<BSResult> right_future = std::async(
            std::launch::async,
            binary_split,
            m,
            b,
            depth + 1,
            max_parallel_depth,
            min_parallel_terms
        );

        left = binary_split(
            a,
            m,
            depth + 1,
            max_parallel_depth,
            min_parallel_terms
        );

        right = right_future.get();
    }
    else
    {
        left = binary_split(
            a,
            m,
            depth + 1,
            max_parallel_depth,
            min_parallel_terms
        );

        right = binary_split(
            m,
            b,
            depth + 1,
            max_parallel_depth,
            min_parallel_terms
        );
    }

    BSResult res;

    res.P = left.P * right.P;
    res.Q = left.Q * right.Q;
    res.T = left.T * right.Q + left.P * right.T;

    return res;
}

std::string format_pi(const cpp_int& pi_scaled, std::uint64_t digits_after_decimal)
{
    std::string raw = pi_scaled.convert_to<std::string>();

    std::uint64_t needed_length = digits_after_decimal + 1;

    if (raw.size() < needed_length)
        raw.insert(raw.begin(), needed_length - raw.size(), '0');

    raw = raw.substr(0, static_cast<std::size_t>(needed_length));

    raw.insert(raw.begin() + 1, '.');

    return raw;
}

unsigned parallel_depth_from_threads(unsigned wanted_threads)
{
    if (wanted_threads < 2)
        return 0;

    unsigned depth = 0;
    unsigned threads = 1;

    while (threads * 2 <= wanted_threads)
    {
        threads *= 2;
        depth++;
    }

    return depth;
}

std::string compute_pi_chudnovsky(
    std::uint64_t digits_after_decimal,
    unsigned wanted_threads
)
{
    const std::uint64_t guard_digits = 20;

    std::uint64_t calculation_digits = digits_after_decimal + guard_digits;

    long double digits_per_term = 14.1816474627254776555L;

    std::uint64_t terms =
        static_cast<std::uint64_t>(
            static_cast<long double>(calculation_digits) / digits_per_term
        ) + 2;

    unsigned max_parallel_depth = parallel_depth_from_threads(wanted_threads);

    std::uint64_t min_parallel_terms = 32;

    BSResult bs = binary_split(
        0,
        terms,
        0,
        max_parallel_depth,
        min_parallel_terms
    );

    cpp_int scale = pow_uint(10, calculation_digits);

    cpp_int sqrt_arg = cpp_int(10005) * scale * scale;

    cpp_int sqrt_10005_scaled = integer_sqrt(sqrt_arg);

    cpp_int pi_scaled = (bs.Q * 426880 * sqrt_10005_scaled) / bs.T;

    return format_pi(pi_scaled, digits_after_decimal);
}

int main(int argc, char** argv)
{
    std::signal(SIGINT, handle_sigint);

    unsigned hardware_threads = std::thread::hardware_concurrency();

    if (hardware_threads == 0)
        hardware_threads = 2;

    unsigned wanted_threads = hardware_threads;

    // Ziel: Ein Block soll ungefähr 60 Sekunden dauern.
    double target_block_seconds = 60.0;

    // Startwert. Das Programm passt diese Zahl nach jedem Block automatisch an.
    std::uint64_t block_digits = 1000;

    // Minimalgrenze: 1 neue Nachkommastelle pro Block.
    std::uint64_t min_block_digits = 1;

    // Sicherheits-Obergrenze.
    std::uint64_t max_block_digits = 1000000;

    // Nach ca. 60 Sekunden wird ein Checkpoint gespeichert.
    const double checkpoint_seconds = 60.0;
    bool checkpoint_written = false;

    if (argc >= 2)
    {
        std::istringstream ss(argv[1]);
        ss >> target_block_seconds;

        if (!ss || target_block_seconds <= 0.0)
        {
            std::cerr << "Ungueltige Blockzeit.\n";
            std::cerr << "Beispiel: ./Pi 60\n";
            return 1;
        }
    }

    if (argc >= 3)
    {
        std::istringstream ss(argv[2]);
        ss >> wanted_threads;

        if (!ss || wanted_threads == 0)
        {
            std::cerr << "Ungueltige Threadzahl.\n";
            std::cerr << "Beispiel: ./Pi 60 2\n";
            return 1;
        }
    }

    std::ofstream out(
        "pi_chudnovsky_live.txt",
        std::ios::out | std::ios::trunc
    );

    if (!out)
    {
        std::cerr << "Fehler: pi_chudnovsky_live.txt konnte nicht erstellt werden.\n";
        return 1;
    }

    std::ofstream status(
        "pi_chudnovsky_status.txt",
        std::ios::out | std::ios::trunc
    );

    if (!status)
    {
        std::cerr << "Fehler: pi_chudnovsky_status.txt konnte nicht erstellt werden.\n";
        return 1;
    }

    std::uint64_t target_digits = 0;
    std::uint64_t printed_decimal_digits = 0;

    std::size_t already_printed_chars = 0;

    auto start = std::chrono::steady_clock::now();

    status << "Chudnovsky-Live Statusdatei\n";
    status << "Ziel-Blockzeit: " << target_block_seconds << " Sekunden\n";
    status << "Minimaler Block: " << min_block_digits << " Nachkommastelle\n";
    status << "Threads: " << wanted_threads << "\n\n";
    status.flush();

    std::cerr << "Chudnovsky-Live gestartet.\n";
    std::cerr << "Stoppen mit Ctrl+C.\n";
    std::cerr << "Ziel-Blockzeit: "
              << target_block_seconds
              << " Sekunden\n";
    std::cerr << "Start-Blockgroesse: "
              << block_digits
              << " neue Nachkommastellen\n";
    std::cerr << "Minimaler Block: "
              << min_block_digits
              << " neue Nachkommastelle\n";
    std::cerr << "Threads: "
              << wanted_threads
              << "\n";
    std::cerr << "Pi-Datei: pi_chudnovsky_live.txt\n";
    std::cerr << "Status-Datei: pi_chudnovsky_status.txt\n\n";

    std::cout << "Pi = ";
    out << "Pi = ";

    while (running)
    {
        std::uint64_t current_block_digits = block_digits;

        target_digits += current_block_digits;

        auto block_start = std::chrono::steady_clock::now();

        std::cerr << "\n[Block] Berechne bis "
                  << target_digits
                  << " Nachkommastellen...\n";

        std::string pi_text = compute_pi_chudnovsky(
            target_digits,
            wanted_threads
        );

        std::string new_part;

        if (already_printed_chars < pi_text.size())
            new_part = pi_text.substr(already_printed_chars);

        std::cout << new_part << std::flush;
        out << new_part << std::flush;

        already_printed_chars = pi_text.size();
        printed_decimal_digits = target_digits;

        auto block_end = std::chrono::steady_clock::now();

        std::chrono::duration<double> block_time = block_end - block_start;
        std::chrono::duration<double> total_time = block_end - start;

        double block_seconds = block_time.count();
        double total_seconds = total_time.count();

        double block_digits_per_second = 0.0;
        double total_digits_per_second = 0.0;

        if (block_seconds > 0.0)
        {
            block_digits_per_second =
                static_cast<double>(current_block_digits) / block_seconds;
        }

        if (total_seconds > 0.0)
        {
            total_digits_per_second =
                static_cast<double>(printed_decimal_digits) / total_seconds;
        }

        std::cerr << std::fixed << std::setprecision(2);

        std::cerr << "\n[Status] Fertig bis "
                  << printed_decimal_digits
                  << " Nachkommastellen"
                  << " | Blockzeit: "
                  << block_seconds
                  << " s"
                  << " | Block: "
                  << block_digits_per_second
                  << " Stellen/s"
                  << " | Gesamt: "
                  << total_digits_per_second
                  << " Stellen/s"
                  << " | Gesamtzeit: "
                  << total_seconds
                  << " s\n";

        status << std::fixed << std::setprecision(2);
        status << "[Block] Bis "
               << printed_decimal_digits
               << " Nachkommastellen"
               << " | Blockzeit: "
               << block_seconds
               << " s"
               << " | Block: "
               << block_digits_per_second
               << " Stellen/s"
               << " | Gesamt: "
               << total_digits_per_second
               << " Stellen/s"
               << " | Gesamtzeit: "
               << total_seconds
               << " s\n";
        status.flush();

        if (!checkpoint_written && total_seconds >= checkpoint_seconds)
        {
            checkpoint_written = true;

            status << "\n[60-Sekunden-Marke erreicht]\n";
            status << "Tatsaechliche Zeit beim naechsten Blockende: "
                   << total_seconds
                   << " s\n";
            status << "Erreichte Nachkommastellen: "
                   << printed_decimal_digits
                   << "\n";
            status << "Letzte Blockgroesse: "
                   << current_block_digits
                   << " neue Nachkommastellen\n";
            status << "Letzte Blockgeschwindigkeit: "
                   << block_digits_per_second
                   << " Stellen/s\n";
            status << "Gesamtdurchschnitt bis dahin: "
                   << total_digits_per_second
                   << " Stellen/s\n";
            status << "Programm laeuft danach ohne Abbruch weiter.\n\n";
            status.flush();

            std::cerr << "\n[Checkpoint] 60-Sekunden-Marke gespeichert.\n";
            std::cerr << "[Checkpoint] Erreicht: "
                      << printed_decimal_digits
                      << " Nachkommastellen nach "
                      << total_seconds
                      << " s\n";
            std::cerr << "[Checkpoint] Programm laeuft weiter.\n";
        }

        /*
            Automatische Blockgroesse:
            Wenn der letzte Block kuerzer als Zielzeit war, wird der naechste groesser.
            Wenn der letzte Block laenger als Zielzeit war, wird der naechste kleiner.

            Die Anpassung wird begrenzt, damit die Blockgroesse nicht extrem springt.
        */
        double ratio = 1.0;

        if (block_seconds > 0.0)
            ratio = target_block_seconds / block_seconds;

        if (ratio < 0.50)
            ratio = 0.50;

        if (ratio > 2.00)
            ratio = 2.00;

        std::uint64_t next_block_digits =
            static_cast<std::uint64_t>(
                static_cast<double>(current_block_digits) * ratio
            );

        if (next_block_digits < min_block_digits)
            next_block_digits = min_block_digits;

        if (next_block_digits > max_block_digits)
            next_block_digits = max_block_digits;

        std::cerr << "[Auto] Naechster Block: "
                  << next_block_digits
                  << " neue Nachkommastellen\n";

        block_digits = next_block_digits;
    }

    auto end = std::chrono::steady_clock::now();

    std::chrono::duration<double> total_time = end - start;

    std::cout << "\n\nGestoppt.\n";

    std::cerr << "\nGestoppt.\n";
    std::cerr << "Berechnete Nachkommastellen: "
              << printed_decimal_digits
              << "\n";
    std::cerr << "Laufzeit: "
              << total_time.count()
              << " s\n";

    out << "\n\nGestoppt.\n";
    out << "Berechnete Nachkommastellen: "
        << printed_decimal_digits
        << "\n";
    out << "Laufzeit: "
        << total_time.count()
        << " s\n";

    status << "\n[Programm beendet]\n";
    status << "Berechnete Nachkommastellen: "
           << printed_decimal_digits
           << "\n";
    status << "Gesamtlaufzeit: "
           << total_time.count()
           << " s\n";

    if (!checkpoint_written)
    {
        status << "Hinweis: Die 60-Sekunden-Marke wurde vor Programmende nicht erreicht.\n";
    }

    status.flush();

    return 0;
}