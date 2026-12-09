// Offline QuantLib pricing oracle for Task B.

#include <ql/quantlib.hpp>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace QuantLib;

class FixtureDayCounter final : public DayCounter {
  private:
    class Impl final : public DayCounter::Impl {
      public:
        std::string name() const override {
            return "TaskB-10000-units";
        }

        Time yearFraction(const Date& start,
                          const Date& end,
                          const Date&,
                          const Date&) const override {
            // Synthetic date steps preserve the fixture's four-decimal years.
            return static_cast<Time>(end - start) / 10000.0;
        }
    };

  public:
    FixtureDayCounter() : DayCounter(ext::make_shared<Impl>()) {}
};

struct Parameters {
    std::string id;
    Option::Type optionType;
    Real spot;
    Real strike;
    Time maturity;
    Rate rate;
    Volatility volatility;
    std::vector<std::pair<Time, Real>> dividends;
};

struct Result {
    Real price;
    Real delta;
};

std::string jsonString(const std::string& json, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*\"([^\"]+)\"");
    std::smatch match;
    if (!std::regex_search(json, match, pattern))
        throw std::runtime_error("missing string field " + key);
    return match[1].str();
}

Real jsonNumber(const std::string& json, const std::string& key) {
    const std::regex pattern(
        "\"" + key +
        "\"\\s*:\\s*([-+]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][-+]?[0-9]+)?)");
    std::smatch match;
    if (!std::regex_search(json, match, pattern))
        throw std::runtime_error("missing number field " + key);
    return std::stod(match[1].str());
}

Parameters parseRecord(const std::string& json) {
    const std::string option = jsonString(json, "option_type");
    Option::Type optionType;
    if (option == "call")
        optionType = Option::Call;
    else if (option == "put")
        optionType = Option::Put;
    else
        throw std::runtime_error("unsupported option_type " + option);

    Parameters result{
        jsonString(json, "id"),
        optionType,
        jsonNumber(json, "S0"),
        jsonNumber(json, "K"),
        jsonNumber(json, "T"),
        jsonNumber(json, "r"),
        jsonNumber(json, "sigma"),
        {}
    };

    const auto dividendsKey = json.find("\"dividends\"");
    if (dividendsKey == std::string::npos)
        throw std::runtime_error("missing dividends field");
    const std::string dividendData = json.substr(dividendsKey);
    const std::regex dividendPattern(
        R"(\{\s*"t"\s*:\s*([-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)\s*,\s*"amount"\s*:\s*([-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)\s*\})");
    for (std::sregex_iterator it(dividendData.begin(), dividendData.end(), dividendPattern), end;
         it != end;
         ++it) {
        result.dividends.emplace_back(
            std::stod((*it)[1].str()), std::stod((*it)[2].str()));
    }
    return result;
}

Result price(const Parameters& parameters,
            const Date& evaluationDate,
            const DayCounter& dayCounter,
            Size timeGrid,
            Size spaceGrid) {
    Settings::instance().evaluationDate() = evaluationDate;
    const Date expiryDate =
        evaluationDate + static_cast<Integer>(std::lround(parameters.maturity * 10000.0));
    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(parameters.spot));
    const Handle<YieldTermStructure> dividendYield(
        ext::make_shared<FlatForward>(evaluationDate, 0.0, dayCounter));
    const Handle<YieldTermStructure> riskFree(
        ext::make_shared<FlatForward>(evaluationDate, parameters.rate, dayCounter));
    const Handle<BlackVolTermStructure> volatility(
        ext::make_shared<BlackConstantVol>(
            evaluationDate, NullCalendar(), parameters.volatility, dayCounter));
    const auto process = ext::make_shared<BlackScholesMertonProcess>(
        spot, dividendYield, riskFree, volatility);

    DividendSchedule dividends;
    dividends.reserve(parameters.dividends.size());
    for (const auto& [time, amount] : parameters.dividends) {
        const Date exDate =
            evaluationDate + static_cast<Integer>(std::lround(time * 10000.0));
        dividends.push_back(ext::make_shared<FixedDividend>(amount, exDate));
    }

    const auto payoff =
        ext::make_shared<PlainVanillaPayoff>(parameters.optionType, parameters.strike);
    const auto exercise = ext::make_shared<AmericanExercise>(evaluationDate, expiryDate);
    VanillaOption option(payoff, exercise);
    option.setPricingEngine(ext::make_shared<FdBlackScholesVanillaEngine>(
        process,
        dividends,
        timeGrid,
        spaceGrid,
        2,
        FdmSchemeDesc::CrankNicolson(),
        false,
        -Null<Real>(),
        FdBlackScholesVanillaEngine::Spot));
    return {option.NPV(), option.delta()};
}

void writeCsv(const std::string& inputPath,
              const std::string& outputPath,
              Size timeGrid,
              Size spaceGrid) {
    std::ifstream input(inputPath);
    if (!input)
        throw std::runtime_error("cannot open input JSONL");
    std::ofstream output(outputPath);
    if (!output)
        throw std::runtime_error("cannot open output CSV");

    const Date evaluationDate(1, January, 2024);
    const FixtureDayCounter dayCounter;
    output << "id,price,delta,grid\n" << std::setprecision(17);
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty())
            continue;
        const Parameters parameters = parseRecord(line);
        const Result result =
            price(parameters, evaluationDate, dayCounter, timeGrid, spaceGrid);
        output << parameters.id << ',' << result.price << ',' << result.delta << ','
               << timeGrid << 'x' << spaceGrid << '\n';
    }
    if (!input.eof())
        throw std::runtime_error("failed while reading input JSONL");
    if (!output)
        throw std::runtime_error("failed while writing output CSV");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: quantlib_task_b INPUT.jsonl OUTPUT.csv TIME_GRID SPACE_GRID\n";
        return 2;
    }
    try {
        const auto timeGrid = static_cast<QuantLib::Size>(std::stoul(argv[3]));
        const auto spaceGrid = static_cast<QuantLib::Size>(std::stoul(argv[4]));
        if (timeGrid < 2 || spaceGrid < 2)
            throw std::runtime_error("grid dimensions must be at least 2");
        writeCsv(argv[1], argv[2], timeGrid, spaceGrid);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
