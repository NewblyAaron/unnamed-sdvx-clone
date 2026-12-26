#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

// Pure C++17 implementation of SDVX Nabla's GameInputTumamiCursor model
// (reverse-engineered from soundvoltex.dll: 0x49ed50, 0x49f070, 0x4a4610,
// 0x4a50f0, 0x4a6180, 0x4a62b0).
//
// Zero engine/SDL/OpenGL/PCH dependencies so unit tests can include it directly.
class ArcadeLaserCursor
{
public:
	static constexpr float STEP_SEC = 0.002f;
	static constexpr float BASE_LENIENCY = 0.125f;
	static constexpr float ENTRY_LOCK_SEC = 0.04f;
	static constexpr float TRACK_LOCK_SEC = 0.08f;
	static constexpr float SLAM_SNAP_SEC = 0.08f;
	static constexpr float REVERSAL_GRACE_SEC = 0.04f;
	static constexpr float FLATTEN_GRACE_SEC = 0.02f;
	static constexpr float GRACE_MIN_RUN_SEC = 0.10f;
	static constexpr float SLOPE_SPLIT_THRESHOLD = 0.7f;
	static constexpr float MICRO_FLAT_EPS = 2.0f / 127.0f;
	static constexpr float INPUT_BUFFER_SEC = 83.333336f * 0.001f;
	static constexpr float SPIKE_ACCEL_THRESH = 0.05f;
	static constexpr float SPIKE_DELTA_THRESH = 0.2f;
	static constexpr float INPUT_DIR_EPS = 1e-5f;
	static constexpr float ON_LASER_HISTORY_SEC = 0.25f;
	static constexpr int MAX_SUBSTEPS = 250;
	static constexpr double HIGH_BPM_THRESHOLD = 255.0;

	struct TimingPointInfo
	{
		double timeMs = 0.0;
		double beatDurationMs = 500.0; // 60000.0 / BPM
		int tickrateOffset = 0;        // USC multiplier: ticks/bar *= 2^tickrateOffset
	};

	// Direction encoding matching arcade: 0 = straight, 1 = left (-), 2 = right (+)
	struct ControlPoint
	{
		float timeSec = 0.0f;
		float pos = 0.0f;
	};

	struct SegmentDir
	{
		float timeSec = 0.0f;
		int dir = 0;
		bool isGraceZone = false;
	};

	struct ChainData
	{
		float startTimeSec = 0.0f;
		float endTimeSec = 0.0f;
		float wideScale = 1.0f;
		std::vector<ControlPoint> points;
		std::vector<float> slamTimesSec;
		std::vector<SegmentDir> dirTable;
	};

	struct InputSample
	{
		float timeSec = 0.0f;
		float delta = 0.0f;
		float accel = 0.0f;
	};

	ArcadeLaserCursor() = default;

	void Reset()
	{
		m_chainQueue.clear();
		m_hasActive = false;
		m_active = ChainData{};
		m_inputBuffer.clear();
		m_onLaserTimestamps.clear();
		m_initialized = false;
		m_lastTimeSec = 0.0f;
		m_cursorPos = 0.0f;
		m_targetPos = 0.0f;
		m_prevTargetPos = 0.0f;
		m_isOnLaser = false;
		m_assistLockActive = false;
		m_assistLockUntil = 0.0f;
		m_slamSnapActive = false;
		m_slamSnapUntil = 0.0f;
		m_lockedInputDir = 0;
		m_rawInputDir = 0;
	}

	static int GetInstantInputDir(float delta)
	{
		if (delta > INPUT_DIR_EPS)
			return 2;
		if (delta < -INPUT_DIR_EPS)
			return 1;
		return 0;
	}

	// Matches SDVX Nabla CVoxFile (0x300389..0x300561) tick spacing:
	//   BPM < 255.0  -> 1/16th note (0.25 quarter-note beats)
	//   BPM >= 255.0 -> 1/8th note  (0.50 quarter-note beats), no further halving at 512+
	// Walks piecewise across any mid-laser or mid-tick BPM changes.
	static std::vector<int64_t> GenerateSectionTicks(
		double startMs,
		double endMs,
		bool skipFirst,
		const std::vector<TimingPointInfo>& timingPoints)
	{
		std::vector<int64_t> out;
		if (timingPoints.empty() || endMs - startMs < 0.5)
			return out;

		std::size_t tpIdx = 0;
		for (std::size_t k = 0; k < timingPoints.size(); ++k)
		{
			if (timingPoints[k].timeMs <= startMs + 1e-6)
				tpIdx = k;
			else
				break;
		}

		double t = startMs;
		std::size_t tickIndex = 0;
		while (t < endMs - 0.5)
		{
			while (tpIdx + 1 < timingPoints.size() && timingPoints[tpIdx + 1].timeMs <= t + 1e-6)
				++tpIdx;

			if (!(skipFirst && tickIndex == 0))
			{
				const int64_t rounded = static_cast<int64_t>(std::llround(t));
				if (out.empty() || out.back() != rounded)
					out.push_back(rounded);
			}

			const double beatDur = std::max(timingPoints[tpIdx].beatDurationMs, 1e-3);
			const double bpm = 60000.0 / beatDur;
			const double baseBeats = (bpm < HIGH_BPM_THRESHOLD) ? 0.25 : 0.5;
			const double stepBeats = baseBeats * std::pow(2.0, -static_cast<double>(timingPoints[tpIdx].tickrateOffset));

			double remBeats = stepBeats;
			while (remBeats > 1e-9)
			{
				const double curBeatDur = std::max(timingPoints[tpIdx].beatDurationMs, 1e-3);
				if (tpIdx + 1 < timingPoints.size())
				{
					const double nextTpTime = timingPoints[tpIdx + 1].timeMs;
					if (nextTpTime <= t + 1e-9)
					{
						++tpIdx;
						continue;
					}
					const double availBeats = (nextTpTime - t) / curBeatDur;
					if (availBeats <= remBeats + 1e-9)
					{
						t = nextTpTime;
						remBeats -= std::max(0.0, availBeats);
						++tpIdx;
						continue;
					}
				}
				t += remBeats * curBeatDur;
				remBeats = 0.0;
			}
			++tickIndex;
		}

		return out;
	}

	static ChainData BuildChainData(
		const std::vector<ControlPoint>& rawPoints,
		const std::vector<float>& slamTimesSec,
		float wideScale = 1.0f)
	{
		ChainData chain;
		chain.points = rawPoints;
		chain.slamTimesSec = slamTimesSec;
		chain.wideScale = std::max(wideScale, 1.0f);

		if (rawPoints.empty())
			return chain;

		chain.startTimeSec = rawPoints.front().timeSec;
		chain.endTimeSec = rawPoints.back().timeSec;

		if (rawPoints.size() == 1)
		{
			chain.dirTable.push_back({ chain.startTimeSec, 0, false });
			return chain;
		}

		struct Run
		{
			int dir = 0;
			std::size_t startIdx = 0;
			std::size_t endIdx = 0;
		};

		std::vector<Run> runs;
		float prevSlope = 0.0f;

		for (std::size_t i = 0; i + 1 < rawPoints.size(); ++i)
		{
			const ControlPoint& p0 = rawPoints[i];
			const ControlPoint& p1 = rawPoints[i + 1];
			const bool sameTime = ApproxEqual(p0.timeSec, p1.timeSec);
			const bool samePos = ApproxEqual(p0.pos, p1.pos);

			int dir = 0;
			if (!samePos)
				dir = (p1.pos > p0.pos) ? 2 : 1;

			float slope = 0.0f;
			if (sameTime)
				slope = (dir == 2) ? 1000.0f : -1000.0f;
			else
				slope = (p1.pos - p0.pos) / (p1.timeSec - p0.timeSec);

			const bool startNewRun =
				runs.empty() ||
				dir != runs.back().dir ||
				std::fabs(slope - prevSlope) > SLOPE_SPLIT_THRESHOLD;

			if (startNewRun)
			{
				if (!runs.empty())
					runs.back().endIdx = i;
				runs.push_back({ dir, i, i + 1 });
			}
			else
			{
				runs.back().endIdx = i + 1;
			}
			prevSlope = slope;
		}

		auto emitGraceIfNeeded = [&](float nextTime, int nextDir)
		{
			if (chain.dirTable.empty())
				return;
			const SegmentDir& prev = chain.dirTable.back();
			if (prev.dir == 0 || prev.dir == nextDir)
				return;
			if ((nextTime - prev.timeSec) <= GRACE_MIN_RUN_SEC)
				return;
			const float lead = (nextDir != 0) ? REVERSAL_GRACE_SEC : FLATTEN_GRACE_SEC;
			const float graceTime = nextTime - lead;
			if (graceTime > prev.timeSec)
				chain.dirTable.push_back({ graceTime, prev.dir, true });
		};

		auto emitEntry = [&](float timeSec, int dir)
		{
			if (!chain.dirTable.empty() &&
				!chain.dirTable.back().isGraceZone &&
				chain.dirTable.back().dir == dir)
			{
				return;
			}
			emitGraceIfNeeded(timeSec, dir);
			chain.dirTable.push_back({ timeSec, dir, false });
		};

		for (const Run& run : runs)
		{
			const float startPos = rawPoints[run.startIdx].pos;
			const float endPos = rawPoints[run.endIdx].pos;

			std::size_t trimStart = run.startIdx;
			bool allFlat = true;
			for (std::size_t k = run.startIdx; k < run.endIdx; ++k)
			{
				if (std::fabs(rawPoints[k + 1].pos - startPos) > MICRO_FLAT_EPS)
				{
					trimStart = k;
					allFlat = false;
					break;
				}
			}

			if (run.dir == 0 || allFlat)
			{
				emitEntry(rawPoints[run.startIdx].timeSec, 0);
				continue;
			}

			std::size_t trimEnd = run.endIdx;
			for (std::size_t k = run.endIdx; k > trimStart; --k)
			{
				if (std::fabs(rawPoints[k - 1].pos - endPos) > MICRO_FLAT_EPS)
				{
					trimEnd = k;
					break;
				}
			}

			if (trimStart > run.startIdx)
				emitEntry(rawPoints[run.startIdx].timeSec, 0);

			emitEntry(rawPoints[trimStart].timeSec, run.dir);

			if (trimEnd < run.endIdx)
				emitEntry(rawPoints[trimEnd].timeSec, 0);
		}

		if (chain.dirTable.empty())
			chain.dirTable.push_back({ chain.startTimeSec, 0, false });

		return chain;
	}

	void EnqueueChain(ChainData chain)
	{
		if (chain.points.empty())
			return;
		m_chainQueue.push_back(std::move(chain));
	}

	void EnqueueChain(
		const std::vector<ControlPoint>& rawPoints,
		const std::vector<float>& slamTimesSec,
		float wideScale = 1.0f)
	{
		if (rawPoints.empty())
			return;
		m_chainQueue.push_back(BuildChainData(rawPoints, slamTimesSec, wideScale));
	}

	void PushInput(float timeSec, float frameDelta)
	{
		const float accel = m_inputBuffer.empty()
			? frameDelta
			: (frameDelta - m_inputBuffer.back().delta);
		m_inputBuffer.push_back({ timeSec, frameDelta, accel });
		while (!m_inputBuffer.empty() &&
			(timeSec - m_inputBuffer.front().timeSec) > INPUT_BUFFER_SEC)
		{
			m_inputBuffer.pop_front();
		}
	}

	int GetFilteredInputDir() const
	{
		if (m_inputBuffer.empty())
			return 0;

		// Scan backwards for the latest sample passing the arcade spike filter
		// (0x49f070). Fall back to the latest sample if all samples are fast flicks
		// so intentional slams still register.
		for (auto it = m_inputBuffer.rbegin(); it != m_inputBuffer.rend(); ++it)
		{
			if (std::fabs(it->accel) < SPIKE_ACCEL_THRESH &&
				std::fabs(it->delta) < SPIKE_DELTA_THRESH)
			{
				return GetInstantInputDir(it->delta);
			}
		}

		return GetInstantInputDir(m_inputBuffer.back().delta);
	}

	void StepTo(float targetTimeSec, float frameDelta, bool autoplay)
	{
		if (!m_initialized || targetTimeSec < m_lastTimeSec || (targetTimeSec - m_lastTimeSec) > 0.5f)
		{
			m_initialized = true;
			m_lastTimeSec = targetTimeSec;
			m_StepSub(targetTimeSec, targetTimeSec, frameDelta, autoplay);
			return;
		}

		const float totalDt = targetTimeSec - m_lastTimeSec;
		if (totalDt <= 0.0f)
		{
			m_StepSub(targetTimeSec, targetTimeSec, frameDelta, autoplay);
			return;
		}

		int steps = static_cast<int>(std::ceil(totalDt / STEP_SEC));
		if (steps < 1)
			steps = 1;
		else if (steps > MAX_SUBSTEPS)
			steps = MAX_SUBSTEPS;

		const float subDt = totalDt / static_cast<float>(steps);
		const float subDelta = frameDelta / static_cast<float>(steps);
		float prevT = m_lastTimeSec;

		for (int i = 0; i < steps; ++i)
		{
			const float t = (i + 1 == steps) ? targetTimeSec : (prevT + subDt);
			m_StepSub(prevT, t, subDelta, autoplay);
			prevT = t;
		}

		m_lastTimeSec = targetTimeSec;
	}

	bool ConsumeOnLaserInWindow(float tickTimeSec, float earlySec, float lateSec)
	{
		for (auto it = m_onLaserTimestamps.begin(); it != m_onLaserTimestamps.end(); ++it)
		{
			const float diff = *it - tickTimeSec;
			if (diff >= -earlySec && diff <= lateSec)
			{
				m_onLaserTimestamps.erase(it);
				return true;
			}
		}
		return false;
	}

	void NotifySlamHit(float slamDestPos, float timeSec)
	{
		m_cursorPos = std::clamp(slamDestPos, 0.0f, 1.0f);
		m_isOnLaser = true;
		m_slamSnapUntil = timeSec + SLAM_SNAP_SEC;
		m_slamSnapActive = true;
		m_onLaserTimestamps.push_back(timeSec);
	}

	void SetCursorPos(float pos)
	{
		m_cursorPos = std::clamp(pos, 0.0f, 1.0f);
	}

	bool HasActiveChain() const { return m_hasActive; }
	float GetCursorPos() const { return m_cursorPos; }
	float GetTargetPos() const { return m_targetPos; }
	bool IsOnLaser() const { return m_isOnLaser; }
	int GetRawInputDir() const { return m_rawInputDir; }
	bool IsAssistLockActive() const { return m_assistLockActive; }
	bool IsSlamSnapActive() const { return m_slamSnapActive; }
	const std::deque<ChainData>& GetChainQueue() const { return m_chainQueue; }

private:
	static bool ApproxEqual(float a, float b)
	{
		constexpr float EPS = 1.1920928955078125e-7f;
		const float scale = std::max({ 1.0f, std::fabs(a), std::fabs(b) });
		return std::fabs(a - b) <= EPS * scale;
	}

	static float SampleChainPos(const ChainData& chain, float timeSec)
	{
		const auto& pts = chain.points;
		if (pts.empty())
			return 0.0f;
		if (timeSec <= pts.front().timeSec)
		{
			// Handle slam starting at startTimeSec
			float pos = pts.front().pos;
			for (std::size_t i = 0; i + 1 < pts.size(); ++i)
			{
				if (ApproxEqual(pts[i].timeSec, pts.front().timeSec) &&
					ApproxEqual(pts[i + 1].timeSec, pts.front().timeSec) &&
					timeSec >= pts[i].timeSec)
				{
					pos = pts[i + 1].pos;
				}
				else
				{
					break;
				}
			}
			return pos;
		}
		if (timeSec >= pts.back().timeSec)
			return pts.back().pos;

		for (std::size_t i = 0; i + 1 < pts.size(); ++i)
		{
			const ControlPoint& p0 = pts[i];
			const ControlPoint& p1 = pts[i + 1];
			if (ApproxEqual(p0.timeSec, p1.timeSec))
			{
				if (timeSec >= p0.timeSec)
					continue;
				return p0.pos;
			}
			if (timeSec <= p1.timeSec)
			{
				const float f = std::clamp((timeSec - p0.timeSec) / (p1.timeSec - p0.timeSec), 0.0f, 1.0f);
				return p0.pos + (p1.pos - p0.pos) * f;
			}
		}

		return pts.back().pos;
	}

	void m_TryActivateQueued(float t, bool& justActivated)
	{
		while (!m_chainQueue.empty() && m_chainQueue.front().endTimeSec < t)
		{
			m_chainQueue.pop_front();
		}

		if (!m_hasActive && !m_chainQueue.empty() && t >= m_chainQueue.front().startTimeSec)
		{
			m_active = std::move(m_chainQueue.front());
			m_chainQueue.pop_front();
			m_hasActive = true;
			justActivated = true;
			m_cursorPos = m_active.points.front().pos;
			m_targetPos = m_cursorPos;
			m_prevTargetPos = m_cursorPos;
			m_isOnLaser = true;
			m_assistLockUntil = t + ENTRY_LOCK_SEC;
			m_assistLockActive = true;
			m_slamSnapActive = false;
			m_lockedInputDir = 0;
		}
	}

	void m_StepSub(float prevT, float t, float subDelta, bool autoplay)
	{
		bool justActivated = false;

		if (m_hasActive && t > m_active.endTimeSec)
		{
			m_hasActive = false;
			m_isOnLaser = false;
			m_assistLockActive = false;
			m_slamSnapActive = false;
			m_lockedInputDir = 0;
		}

		m_TryActivateQueued(t, justActivated);

		const int rawDir = GetInstantInputDir(subDelta);
		m_rawInputDir = rawDir;

		if (!m_hasActive)
		{
			m_PruneHistory(t);
			return;
		}

		m_prevTargetPos = m_targetPos;
		m_targetPos = SampleChainPos(m_active, t);

		// Lookup latest SegmentDir entry at or before t
		int laserDir = 0;
		bool isGraceZone = false;
		for (const SegmentDir& entry : m_active.dirTable)
		{
			if (entry.timeSec <= t)
			{
				laserDir = entry.dir;
				isGraceZone = entry.isGraceZone;
			}
			else
			{
				break;
			}
		}

		// Trigger slam snap window when crossing a slam timestamp
		for (float slamTime : m_active.slamTimesSec)
		{
			const bool crossed = (prevT < slamTime && slamTime <= t);
			const bool atStart = justActivated && ApproxEqual(slamTime, m_active.startTimeSec);
			if (crossed || atStart)
			{
				m_slamSnapUntil = t + SLAM_SNAP_SEC;
				m_slamSnapActive = true;
				m_assistLockActive = false;
				if (m_targetPos > m_prevTargetPos + 1e-6f)
					laserDir = 2;
				else if (m_targetPos < m_prevTargetPos - 1e-6f)
					laserDir = 1;
				break;
			}
		}

		if (m_assistLockActive && t > m_assistLockUntil)
			m_assistLockActive = false;
		if (m_slamSnapActive && t > m_slamSnapUntil)
			m_slamSnapActive = false;

		const float leniency = BASE_LENIENCY / std::max(m_active.wideScale, 1.0f);

		if (autoplay)
		{
			m_cursorPos = m_targetPos;
			m_isOnLaser = true;
			m_lockedInputDir = laserDir;
		}
		else
		{
			if (!m_assistLockActive || rawDir == laserDir)
				m_lockedInputDir = rawDir;

			// Case A: straight or grace zone while already on laser -> stay locked
			if ((laserDir == 0 && m_isOnLaser) || (isGraceZone && m_isOnLaser))
			{
				m_cursorPos = m_targetPos;
				m_lockedInputDir = rawDir;
				m_assistLockUntil = t + ENTRY_LOCK_SEC;
				m_assistLockActive = true;
			}
			// Case B: turning in the laser's direction (or within 80ms tracking lock)
			else if (m_lockedInputDir != 0 && m_lockedInputDir == laserDir)
			{
				if (m_slamSnapActive || m_isOnLaser)
				{
					m_cursorPos = m_targetPos;
				}
				else if (subDelta > 0.0f)
				{
					m_cursorPos = (m_cursorPos < m_targetPos)
						? std::min(m_cursorPos + subDelta, m_targetPos)
						: std::clamp(m_cursorPos + subDelta, 0.0f, 1.0f);
				}
				else if (subDelta < 0.0f)
				{
					m_cursorPos = (m_cursorPos > m_targetPos)
						? std::max(m_cursorPos + subDelta, m_targetPos)
						: std::clamp(m_cursorPos + subDelta, 0.0f, 1.0f);
				}

				m_isOnLaser = (std::fabs(m_cursorPos - m_targetPos) < leniency);
				if (m_isOnLaser && rawDir != 0 && rawDir == laserDir)
				{
					m_assistLockUntil = t + TRACK_LOCK_SEC;
					m_assistLockActive = true;
				}
			}
			// Case C: stopped or wrong direction
			else
			{
				if (m_slamSnapActive || m_assistLockActive)
					m_cursorPos = m_targetPos;
				else
					m_cursorPos = std::clamp(m_cursorPos + subDelta, 0.0f, 1.0f);

				m_isOnLaser = (std::fabs(m_cursorPos - m_targetPos) < leniency);
			}
		}

		m_cursorPos = std::clamp(m_cursorPos, 0.0f, 1.0f);
		if (m_isOnLaser)
			m_onLaserTimestamps.push_back(t);

		m_PruneHistory(t);
	}

	void m_PruneHistory(float t)
	{
		while (!m_onLaserTimestamps.empty() &&
			(t - m_onLaserTimestamps.front()) > ON_LASER_HISTORY_SEC)
		{
			m_onLaserTimestamps.pop_front();
		}
	}

	std::deque<ChainData> m_chainQueue;
	bool m_hasActive = false;
	ChainData m_active;
	std::deque<InputSample> m_inputBuffer;
	std::deque<float> m_onLaserTimestamps;
	bool m_initialized = false;
	float m_lastTimeSec = 0.0f;
	float m_cursorPos = 0.0f;
	float m_targetPos = 0.0f;
	float m_prevTargetPos = 0.0f;
	bool m_isOnLaser = false;
	bool m_assistLockActive = false;
	float m_assistLockUntil = 0.0f;
	bool m_slamSnapActive = false;
	float m_slamSnapUntil = 0.0f;
	int m_lockedInputDir = 0;
	int m_rawInputDir = 0;
};
