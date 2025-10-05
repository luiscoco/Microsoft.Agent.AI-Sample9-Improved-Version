// Program.cs
using System;
using System.ComponentModel;
using System.Linq;
using System.Net.Http;
using System.Net.Http.Json;
using System.Text.Json;
using System.Threading.Tasks;
using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using OpenAI;

namespace WeatherAgentWithApprovals
{
    internal class Program
    {
        // Reusable HTTP client
        private static readonly HttpClient http = new HttpClient();

        // ------------------- Open-Meteo DTOs -------------------
        // Geocoding
        public record GeoResult(GeoItem[]? results);
        public record GeoItem(double latitude, double longitude, string name, string? country);

        // Forecast
        public record WeatherResponse(Current current, Daily daily);
        public record Current(double temperature_2m, double wind_speed_10m, double relative_humidity_2m, int weather_code);
        public record Daily(string[] time, double[] temperature_2m_max, double[] temperature_2m_min, int[] precipitation_probability_max);

        // ------------------- Function Tool (REAL API) -------------------
        [Description("Get real current weather and a short forecast for a city or place using a public API.")]
        private static async Task<string> GetWeatherAsync(
            [Description("City or place name, e.g., 'Amsterdam' or 'Seattle'.")]
            string location)
        {
            if (string.IsNullOrWhiteSpace(location))
                return "Please provide a non-empty location.";

            // 1) Geocode the place -> lat/lon
            var geoUrl = $"https://geocoding-api.open-meteo.com/v1/search?name={Uri.EscapeDataString(location)}&count=1&language=en&format=json";
            var geo = await http.GetFromJsonAsync<GeoResult>(geoUrl);
            var place = geo?.results is { Length: > 0 } ? geo.results![0] : null;
            if (place is null)
                return $"I couldn't find coordinates for '{location}'.";

            // 2) Query weather (current + daily for today/tomorrow)
            //    Units: Celsius + km/h; timezone auto so dates align locally.
            var wxUrl =
                $"https://api.open-meteo.com/v1/forecast?latitude={place.latitude}&longitude={place.longitude}" +
                $"&current=temperature_2m,wind_speed_10m,relative_humidity_2m,weather_code" +
                $"&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max" +
                $"&temperature_unit=celsius&wind_speed_unit=kmh&timezone=auto";
            var wx = await http.GetFromJsonAsync<WeatherResponse>(wxUrl,
                new JsonSerializerOptions { PropertyNameCaseInsensitive = true });

            if (wx?.current is null || wx.daily?.time is null || wx.daily.time.Length == 0)
                return $"I couldn't retrieve weather data for {place.name}, {place.country}.";

            string wdesc = WeatherCodeToText(wx.current.weather_code);

            // Build a compact summary (today + tomorrow if available)
            string todayLine = BuildDailyLine(wx, dayIndex: 0);
            string tomorrowLine = wx.daily.time.Length > 1 ? BuildDailyLine(wx, dayIndex: 1) : "";

            return
                $"Current weather in {place.name}, {place.country}: {wdesc}, " +
                $"{wx.current.temperature_2m:F1}°C, wind {wx.current.wind_speed_10m:F0} km/h, " +
                $"humidity {wx.current.relative_humidity_2m}%.\n" +
                $"{todayLine}" +
                (string.IsNullOrEmpty(tomorrowLine) ? "" : $"\n{tomorrowLine}");
        }

        private static string BuildDailyLine(WeatherResponse wx, int dayIndex)
        {
            string date = wx.daily.time[dayIndex];
            double tmax = wx.daily.temperature_2m_max[dayIndex];
            double tmin = wx.daily.temperature_2m_min[dayIndex];
            int ppop = wx.daily.precipitation_probability_max[dayIndex];
            return $"• {date}: {tmin:F0}–{tmax:F0}°C, precip prob {ppop}%";
        }

        private static string WeatherCodeToText(int code) => code switch
        {
            0 => "Clear",
            1 or 2 => "Mainly clear / partly cloudy",
            3 => "Overcast",
            45 or 48 => "Fog",
            51 or 53 or 55 => "Drizzle",
            56 or 57 => "Freezing drizzle",
            61 or 63 or 65 => "Rain",
            66 or 67 => "Freezing rain",
            71 or 73 or 75 => "Snow",
            77 => "Snow grains",
            80 or 81 or 82 => "Rain showers",
            85 or 86 => "Snow showers",
            95 => "Thunderstorm",
            96 or 99 => "Thunderstorm with hail",
            _ => $"Weather code {code}"
        };

        private static async Task Main()
        {
            try
            {
                // Create the function and wrap it so it REQUIRES human approval
#pragma warning disable MEAI001
                AIFunction weatherFunction = AIFunctionFactory.Create(GetWeatherAsync);
                AIFunction approvalRequiredWeatherFunction = new ApprovalRequiredAIFunction(weatherFunction);
#pragma warning restore MEAI001

                // Agent with the approval-required tool
                AIAgent agent = new AzureOpenAIClient(
                        new Uri("https://myaiserviceluiscoco.openai.azure.com"),
                        new AzureCliCredential())
                    .GetChatClient("gpt-4o-mini")
                    .CreateAIAgent(
                        instructions: "You are a helpful assistant. Use the function tool to answer weather questions with real data.",
                        tools: [approvalRequiredWeatherFunction]
                    );

                // Keep conversation state
                AgentThread thread = agent.GetNewThread();

                // Ask for real weather (the agent will request approval before calling the tool)
                AgentRunResponse response = await agent.RunAsync("What's the weather like in Amsterdam right now, and the forecast for today and tomorrow?", thread);

                // Human-in-the-loop: handle approvals until none left
                while (true)
                {
#pragma warning disable MEAI001
                    var approvalRequests = response.Messages
                        .SelectMany(m => m.Contents)
                        .OfType<FunctionApprovalRequestContent>()
                        .ToList();
#pragma warning restore MEAI001

                    if (approvalRequests.Count == 0)
                        break;

                    foreach (var req in approvalRequests)
                    {
                        string fnName = req.FunctionCall?.Name ?? "(unknown)";
                        string argsJson = JsonSerializer.Serialize(
                            req.FunctionCall?.Arguments ?? new object(),
                            new JsonSerializerOptions { WriteIndented = true });

                        Console.WriteLine($"Approval needed for function: {fnName}");
                        Console.WriteLine($"Arguments: {argsJson}");

                        // Here you could prompt the user Y/N. Demo: auto-approve.
                    }

#pragma warning disable MEAI001
                    var approvalContents = approvalRequests
                        .Select(req => req.CreateResponse(true))
                        .ToArray();
#pragma warning restore MEAI001

                    var approvalMessage = new ChatMessage(ChatRole.User, approvalContents);
                    response = await agent.RunAsync(approvalMessage, thread);
                }

                // Final agent answer (includes real API data from the tool)
                Console.WriteLine("\n=== Agent final response ===");
                Console.WriteLine(response);
            }
            catch (Exception ex)
            {
                Console.WriteLine("\n!!! Error:");
                Console.WriteLine(ex);
            }

            Console.WriteLine("\nDone. Press any key to exit...");
            Console.ReadKey();
        }
    }
}
