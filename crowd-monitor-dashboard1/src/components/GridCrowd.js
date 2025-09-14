import React from "react";

export default function GridCrowd({ videoSrc, alerts = [] }) {
  // This robust check ensures we only render the video when we have a valid URL string.
  const hasVideo = videoSrc && typeof videoSrc === 'string' && videoSrc.length > 0;

  return (
    <div className="bg-neutral-900 p-6 rounded-lg space-y-4">
      <h2 className="text-lg font-semibold">Processed Video & Event Log</h2>
      <div className="relative rounded-lg overflow-hidden shadow-lg bg-black w-full max-w-4xl mx-auto">
        {hasVideo ? (
          <video
            // The 'key' prop is crucial. It forces React to create a new video element
            // when the src changes, preventing issues where the player doesn't update.
            key={videoSrc}
            src={videoSrc}
            controls
            autoPlay
            muted
            loop
            className="w-full h-auto max-h-[500px] object-contain"
          />
        ) : (
          <div className="h-[400px] flex items-center justify-center text-neutral-400 bg-neutral-800/50 rounded-xl border border-dashed border-neutral-600">
            Processed video will appear here.
          </div>
        )}
      </div>

      {alerts && alerts.length > 0 ? (
        <div className="mt-4 p-3 bg-red-900/40 rounded-lg border border-red-600">
          <h3 className="font-semibold text-red-400 mb-2">⚠️ Detected Events</h3>
          <ul className="list-disc list-inside space-y-1 text-sm text-red-300">
            {alerts.map((alert) => (
              <li key={alert.id}>{alert.message}</li>
            ))}
          </ul>
        </div>
      ) : (
        <div className="mt-4 p-3 bg-green-900/40 rounded-lg border border-green-600 text-center">
             <p className="font-semibold text-green-300">✅ All zones are safe. No high-risk events detected.</p>
        </div>
      )}
    </div>
  );
}

