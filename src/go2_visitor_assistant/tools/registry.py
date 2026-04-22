from __future__ import annotations

import difflib
import json
import logging
import re
from pathlib import Path
from typing import Any

import yaml

from ..domain.models import Destination, HostProfile, ResolveResult, VisitorProfile


def _normalize_key(text: str) -> str:
    lowered = text.strip().lower()
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


class DestinationCatalog:
    def __init__(self, path: Path):
        self.path = path
        self.destinations = self._load()

    def _load(self) -> dict[str, Destination]:
        if not self.path.is_file():
            raise FileNotFoundError(f"nav_destinations_not_found:{self.path}")
        parsed = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise RuntimeError("nav_destinations_root_must_be_object")
        frame_id = str(parsed.get("frame_id") or "map").strip() or "map"
        rows = parsed.get("destinations")
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("nav_destinations_must_have_non_empty_destinations")

        destinations: dict[str, Destination] = {}
        alias_owner: dict[str, str] = {}
        for row in rows:
            if not isinstance(row, dict):
                raise RuntimeError("destination_row_must_be_object")
            destination_id = str(row.get("id") or "").strip()
            if not destination_id:
                raise RuntimeError("destination_id_required")
            if destination_id in destinations:
                raise RuntimeError(f"duplicate_destination_id:{destination_id}")

            name = str(row.get("name") or destination_id).strip() or destination_id
            pose = row.get("pose")
            if not isinstance(pose, dict):
                raise RuntimeError(f"destination_pose_missing:{destination_id}")
            x = float(pose["x"])
            y = float(pose["y"])
            yaw_deg = float(pose["yaw_deg"])

            raw_aliases = row.get("aliases") or []
            if not isinstance(raw_aliases, list):
                raise RuntimeError(f"destination_aliases_must_be_list:{destination_id}")
            aliases = []
            for candidate in [destination_id, name, *[str(v) for v in raw_aliases]]:
                norm = _normalize_key(candidate)
                if not norm:
                    continue
                owner = alias_owner.get(norm)
                if owner is not None and owner != destination_id:
                    raise RuntimeError(f"duplicate_destination_alias:{norm}")
                alias_owner[norm] = destination_id
                if norm not in aliases:
                    aliases.append(norm)

            destinations[destination_id] = Destination(
                destination_id=destination_id,
                name=name,
                frame_id=frame_id,
                x=x,
                y=y,
                yaw_deg=yaw_deg,
                aliases=tuple(aliases),
            )
        return destinations


class VisitorRegistry:
    def __init__(self, path: Path, destination_catalog: DestinationCatalog, gallery_metadata_path: Path):
        self.path = path
        self.destination_catalog = destination_catalog
        self.gallery_metadata_path = gallery_metadata_path
        self.arrival_destination_id: str | None
        self.visitors: dict[str, VisitorProfile]
        self.hosts: dict[str, HostProfile]
        self._gallery_people = self._load_gallery_people()
        self.arrival_destination_id, self.visitors, self.hosts = self._load()

    def _load_gallery_people(self) -> set[str]:
        if self.gallery_metadata_path.is_file():
            parsed = json.loads(self.gallery_metadata_path.read_text(encoding="utf-8"))
            people = parsed.get("people")
            if isinstance(people, list):
                return {str(item) for item in people}
        return set()

    def _load(self) -> tuple[str | None, dict[str, VisitorProfile], dict[str, HostProfile]]:
        if not self.path.is_file():
            raise FileNotFoundError(f"visitor_registry_not_found:{self.path}")
        parsed = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise RuntimeError("visitor_registry_root_must_be_object")

        arrival_destination_id_raw = str(parsed.get("arrival_destination_id") or "").strip()
        arrival_destination_id: str | None = None
        if arrival_destination_id_raw:
            if arrival_destination_id_raw in self.destination_catalog.destinations:
                arrival_destination_id = arrival_destination_id_raw
            else:
                logging.warning(
                    "arrival_destination_id '%s' not found in nav destinations; disabling return_to_arrival_pose.",
                    arrival_destination_id_raw,
                )

        visitors_raw = parsed.get("visitors")
        hosts_raw = parsed.get("hosts")
        if not isinstance(visitors_raw, list) or not visitors_raw:
            raise RuntimeError("visitor_registry_visitors_required")
        if not isinstance(hosts_raw, list) or not hosts_raw:
            raise RuntimeError("visitor_registry_hosts_required")

        visitors: dict[str, VisitorProfile] = {}
        visitor_alias_owner: dict[str, str] = {}
        for row in visitors_raw:
            if not isinstance(row, dict):
                raise RuntimeError("visitor_row_must_be_object")
            person_id = str(row.get("person_id") or "").strip()
            if not person_id:
                raise RuntimeError("visitor_person_id_required")
            if self._gallery_people and person_id not in self._gallery_people:
                raise RuntimeError(f"visitor_person_not_in_gallery:{person_id}")

            display_name = str(row.get("display_name") or person_id).strip() or person_id
            host_name = str(row.get("host_name") or "").strip()
            destination_id = str(row.get("destination_id") or "").strip()
            if not host_name:
                raise RuntimeError(f"visitor_host_required:{person_id}")
            if destination_id not in self.destination_catalog.destinations:
                logging.warning(
                    "Skipping visitor '%s': destination '%s' not found in nav destinations.",
                    person_id,
                    destination_id,
                )
                continue

            aliases = []
            for candidate in [person_id, display_name, *[str(v) for v in (row.get("aliases") or [])]]:
                norm = _normalize_key(candidate)
                if not norm:
                    continue
                owner = visitor_alias_owner.get(norm)
                if owner is not None and owner != person_id:
                    raise RuntimeError(f"duplicate_visitor_alias:{norm}")
                visitor_alias_owner[norm] = person_id
                if norm not in aliases:
                    aliases.append(norm)

            visitors[person_id] = VisitorProfile(
                person_id=person_id,
                display_name=display_name,
                host_name=host_name,
                destination_id=destination_id,
                aliases=tuple(aliases),
                confirmation_hint=str(row.get("confirmation_hint") or "").strip(),
            )

        hosts: dict[str, HostProfile] = {}
        host_alias_owner: dict[str, str] = {}
        for row in hosts_raw:
            if not isinstance(row, dict):
                raise RuntimeError("host_row_must_be_object")
            host_name = str(row.get("host_name") or "").strip()
            destination_id = str(row.get("destination_id") or "").strip()
            if not host_name:
                raise RuntimeError("host_name_required")
            if destination_id not in self.destination_catalog.destinations:
                logging.warning(
                    "Skipping host '%s': destination '%s' not found in nav destinations.",
                    host_name,
                    destination_id,
                )
                continue
            aliases = []
            for candidate in [host_name, *[str(v) for v in (row.get("aliases") or [])]]:
                norm = _normalize_key(candidate)
                if not norm:
                    continue
                owner = host_alias_owner.get(norm)
                if owner is not None and owner != host_name:
                    raise RuntimeError(f"duplicate_host_alias:{norm}")
                host_alias_owner[norm] = host_name
                if norm not in aliases:
                    aliases.append(norm)
            hosts[host_name] = HostProfile(
                host_name=host_name,
                destination_id=destination_id,
                aliases=tuple(aliases),
            )

        return arrival_destination_id, visitors, hosts

    def get_visitor_profile(self, person_id: str) -> VisitorProfile:
        try:
            return self.visitors[person_id]
        except KeyError as exc:
            raise KeyError(f"visitor_not_found:{person_id}") from exc

    def resolve_host_or_destination(self, text: str) -> ResolveResult:
        normalized = _normalize_key(text)
        if not normalized:
            return ResolveResult(status="unresolved")

        host_matches: list[HostProfile] = []
        for host in self.hosts.values():
            if any(normalized == alias or alias in normalized for alias in host.aliases):
                host_matches.append(host)

        dest_matches: list[Destination] = []
        for destination in self.destination_catalog.destinations.values():
            if any(normalized == alias or alias in normalized for alias in destination.aliases):
                dest_matches.append(destination)

        if len(host_matches) == 1 and not dest_matches:
            host = host_matches[0]
            destination = self.destination_catalog.destinations[host.destination_id]
            return ResolveResult(
                status="resolved",
                destination_id=destination.destination_id,
                destination_name=destination.name,
                matched_via="host",
                host_name=host.host_name,
            )

        if len(dest_matches) == 1 and not host_matches:
            destination = dest_matches[0]
            return ResolveResult(
                status="resolved",
                destination_id=destination.destination_id,
                destination_name=destination.name,
                matched_via="destination",
            )

        if host_matches or dest_matches:
            return ResolveResult(
                status="ambiguous",
                candidates=self._candidate_rows(host_matches, dest_matches),
            )

        ranked = self._rank_fuzzy(normalized)
        if len(ranked) == 1:
            row = ranked[0]
            return ResolveResult(
                status="resolved",
                destination_id=row["destination_id"],
                destination_name=row["destination_name"],
                matched_via=row["matched_via"],
                host_name=row.get("host_name"),
            )
        if ranked:
            return ResolveResult(status="ambiguous", candidates=ranked)
        return ResolveResult(status="unresolved")

    def _candidate_rows(
        self, host_matches: list[HostProfile], dest_matches: list[Destination]
    ) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for host in host_matches:
            destination = self.destination_catalog.destinations[host.destination_id]
            rows.append(
                {
                    "matched_via": "host",
                    "host_name": host.host_name,
                    "destination_id": destination.destination_id,
                    "destination_name": destination.name,
                }
            )
        for destination in dest_matches:
            rows.append(
                {
                    "matched_via": "destination",
                    "destination_id": destination.destination_id,
                    "destination_name": destination.name,
                }
            )
        return rows

    def _rank_fuzzy(self, normalized: str) -> list[dict[str, str]]:
        scored: list[tuple[float, dict[str, str]]] = []
        for host in self.hosts.values():
            score = max(
                (difflib.SequenceMatcher(None, normalized, alias).ratio() for alias in host.aliases),
                default=0.0,
            )
            if score >= 0.78:
                destination = self.destination_catalog.destinations[host.destination_id]
                scored.append(
                    (
                        score,
                        {
                            "matched_via": "host",
                            "host_name": host.host_name,
                            "destination_id": destination.destination_id,
                            "destination_name": destination.name,
                        },
                    )
                )
        for destination in self.destination_catalog.destinations.values():
            score = max(
                (
                    difflib.SequenceMatcher(None, normalized, alias).ratio()
                    for alias in destination.aliases
                ),
                default=0.0,
            )
            if score >= 0.78:
                scored.append(
                    (
                        score,
                        {
                            "matched_via": "destination",
                            "destination_id": destination.destination_id,
                            "destination_name": destination.name,
                        },
                    )
                )
        scored.sort(key=lambda item: item[0], reverse=True)
        rows: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for _score, row in scored[:3]:
            key = (row["matched_via"], row["destination_id"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
        return rows
